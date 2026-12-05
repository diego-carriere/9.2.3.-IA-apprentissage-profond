import math

import pytest
import torch

from lipogram.metrics import (GRAMMAR_DISABLED_CATEGORIES, GRAMMAR_DISABLED_RULES, degenerate_reason, export_human_csv,
                              fluency, grammar_per_100w, len_ratio, load_grammar_tool, oov_rate, score_rows,
                              sem_sim, sem_sim_raw, summary, unknown_words)
from lipogram.rerank import best_of_n, candidate_rows, composite, length_score

SRC = "Le chat dort sur le canapé depuis ce matin."


@pytest.mark.parametrize("out,truncated,reason", [
    ("", False, "empty"), ("...", False, "empty"),
    ("Mon chat dort sur un divan.", True, "truncated"),
    ("a. a. a. a. a. a. a. a.", False, "repetitive"),
    ("Voici : mon chat dort sur un divan.", False, "meta"),
    ("chat dort", False, "partial_copy"),
    ("Mon chat dort sur un divan, tout au long du matin.", False, None),
])
def test_degenerate(out, truncated, reason):
    assert degenerate_reason(SRC, out, truncated) == reason


def test_length_score():
    assert length_score(1.0) == 1 and length_score(0.7) == 1 and length_score(1.3) == 1
    assert length_score(0.45) == pytest.approx(0.5) and length_score(2.0) == 0


def test_summary_and_rows():
    assert summary([1, 2, 3, float("nan")])["median"] == 2
    rows = [{"source": SRC, "output": "Mon chat dort.", "sem_sim": 0.8, "len_ratio": 0.3, "fluency": -2.0, "degenerate": None},
            {"source": SRC, "output": "Un matou", "sem_sim": 0.4, "len_ratio": 1.0, "fluency": -3.0, "degenerate": "x"}]
    s = score_rows(rows)
    assert s["lipogram_rate"] == 1 and s["degenerate_rate"] == 0.5 and s["len_in_range"] == 0.5
    assert s["sem_sim_mean"] == pytest.approx(0.6)


def _cand(out, sim, flu=-2.0, ratio=1.0, deg=None):
    return {"output": out, "sem_sim": sim, "fluency": flu, "len_ratio": ratio, "degenerate": deg}


def test_best_of_n_prefers_quality_and_skips_degenerate():
    good, worse, broken = _cand("a", 0.9), _cand("b", 0.5), _cand("c", 0.99, deg="repetitive")
    assert best_of_n([worse, broken, good]) is good
    assert best_of_n([broken]) is broken  # fallback when everything is degenerate
    assert composite(good) > composite(worse)
    assert composite(_cand("d", 0.9, flu=float("nan"))) == pytest.approx(0.5 * 0.9 + 0.2)


def test_best_of_n_rejects_forbidden_char():
    with pytest.raises(AssertionError):
        best_of_n([_cand("le chat", 0.9)])


def test_len_ratio():
    assert len_ratio("abcd", "ab") == 0.5 and len_ratio("", "a") == 1


@pytest.mark.slow
def test_fluency_tiny_lm():
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=151936, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                         num_attention_heads=2, num_key_value_heads=1, head_dim=8)).eval()
    texts = ["Un chat dort.", "Mon chat dort sur un divan, tout au long du matin.", "a", ""]
    scores = fluency(texts, model, tok, batch_size=2)
    assert all(s < 0 for s in scores[:2]) and math.isnan(scores[2]) and math.isnan(scores[3])
    # padding must not change a text's score
    assert fluency(texts[:1], model, tok)[0] == pytest.approx(scores[0], abs=1e-4)


def test_export_human_csv(tmp_path):
    rows = [{"id": i, "source": "s", "output": "o"} for i in range(50)]
    export_human_csv(rows, tmp_path / "h.csv", k=30)
    lines = (tmp_path / "h.csv").read_text().splitlines()
    assert len(lines) == 31 and "system" not in lines[0]


def test_best_of_n_non_strict_prefers_lipograms():
    lipo, other = _cand("un chat", 0.5), _cand("le chat", 0.99)
    assert best_of_n([other, lipo], strict=False) is lipo
    assert best_of_n([other], strict=False) is other


def test_unknown_words():
    assert unknown_words("Un garçon fixait la vall, à l'approbation du port.") == ["vall"]
    assert unknown_words("Mon chat dort sur un divan, tout au long du matin.") == []
    assert unknown_words("Chavas fut un bourg du Portugal.") == []  # capitalized = proper noun, not checked
    assert unknown_words("un knout claqua", source="Il fit claquer son knout.") == []  # copied from source
    assert oov_rate("un vall", "") == 0.5


def test_fewshot_targets_pass_lexicon():
    import json
    from lipogram.generate import PROMPTS_DIR
    for line in (PROMPTS_DIR / "fewshot.jsonl").read_text(encoding="utf-8").splitlines():
        ex = json.loads(line)
        assert unknown_words(ex["target"], ex["source"]) == [], ex["target"]


def test_unknown_words_apostrophes_hyphens_and_extra_list():
    assert unknown_words("Aujourd'hui, quelqu'un a pris un sous-sol, dit-on ; va-t-il partir ?") == []
    assert unknown_words("Mon frangin, un toubib, a vu un taupin.") == []  # configs/lexicon_extra.txt
    assert unknown_words("il fut un bon musicos aujourd'hui") == ["musicos"]


def test_lexique_knows_rare_forms_but_not_invented_words():
    # Lexique 3.83: passé simple, subjonctif imparfait, familiar words (pyspellchecker alone rejected all of these)
    assert unknown_words("je fus, il prît, qu'il mourût, un prof au labo, un troubadour, un bailli, un taxon") == []
    assert unknown_words("un hannutons chadival dans la lumi") == ["hannutons", "chadival", "lumi"]


class _FakeEmbedder:
    """Maps 'query: a' -> unit vector from a lookup table, so cosines are exact."""
    def __init__(self, vecs):
        self.vecs = vecs

    def encode(self, xs, **_):
        return torch.tensor([self.vecs[x.removeprefix("query: ")] for x in xs])


def test_sem_sim_recentred():
    c, s = math.cos(math.acos(0.8)), math.sin(math.acos(0.8))  # cosine 0.8 with "a"
    emb = _FakeEmbedder({"a": [1.0, 0.0], "same": [1.0, 0.0], "mid": [c, s], "far": [0.0, 1.0]})
    got = sem_sim(["a"] * 3, ["same", "mid", "far"], emb, floor=0.5)
    assert got == pytest.approx([1.0, 0.6, 0.0], abs=1e-6)  # (0.8-0.5)/0.5 = 0.6; cosine 0 clipped to 0


class _FakeTool:
    def check(self, text):
        return ["m"] * text.count("!")


def test_grammar_per_100w():
    got = grammar_per_100w(["Un chat dort sur un divan !!!", "", "a ! ?"], _FakeTool())
    assert got[0] == pytest.approx(50.0)                 # 3 erreurs / 6 mots d'au moins 2 lettres
    assert math.isnan(got[1]) and math.isnan(got[2])


def test_load_grammar_tool_keeps_spellcheck_off(monkeypatch):
    # Real LanguageTool class, no Java server: the disabled_categories setter replaces the set, so the order matters.
    import language_tool_python

    def no_server(self, *a, **k):
        self._disabled_rules, self._enabled_rules, self._disabled_categories, self._enabled_categories = (
            set(), set(), set(), set())
        self._server = None  # the real __del__ runs after monkeypatch is undone
    monkeypatch.setattr(language_tool_python.LanguageTool, "__init__", no_server)
    tool = load_grammar_tool()
    assert "TYPOS" in tool.disabled_categories
    assert GRAMMAR_DISABLED_CATEGORIES <= tool.disabled_categories and GRAMMAR_DISABLED_RULES <= tool.disabled_rules


class _RecordingEmbedder:
    def __init__(self, name):
        self.lipogram_name, self.seen = name, []

    def encode(self, xs, **_):
        self.seen += xs
        return torch.nn.functional.normalize(torch.ones(len(xs), 2), dim=-1)


def test_sem_sim_raw_prefix_only_for_e5():
    e5 = _RecordingEmbedder("intfloat/multilingual-e5-small")
    mini = _RecordingEmbedder("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    sem_sim_raw(["a"], ["b"], e5), sem_sim_raw(["a"], ["b"], mini)
    assert e5.seen == ["query: a", "query: b"] and mini.seen == ["a", "b"]


def test_candidate_rows_with_explicit_floor(monkeypatch):
    monkeypatch.setattr("lipogram.rerank.fluency", lambda outs, model, tok, batch_size=16: [-1.0] * len(outs))
    emb = _RecordingEmbedder("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    rows = candidate_rows({"id": "x", "kind": "phrases", "text": "Un chat dort."},
                          [{"text": "Un chat dort.", "truncated": False}, {"text": "", "truncated": True}],
                          None, None, emb, floor=0.5)
    assert [r["sem_sim"] for r in rows] == pytest.approx([1.0, 1.0])  # pas d'AssertionError de calibration e5
    assert rows[1]["degenerate"] == "empty" and rows[0]["fluency"] == -1.0


def test_candidate_rows_fluency_small_batches(monkeypatch):
    # 16 candidates under a 7-8B generator with a 128k+ vocabulary: full-vocab float32 log_softmax per batch must fit.
    seen = []
    monkeypatch.setattr("lipogram.rerank.fluency",
                        lambda outs, model, tok, batch_size=16: seen.append(batch_size) or [-1.0] * len(outs))
    emb = _RecordingEmbedder("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    candidate_rows({"id": "x", "text": "Un chat dort."}, [{"text": "Un chat dort.", "truncated": False}] * 16,
                   None, None, emb, floor=0.5)
    assert seen and max(seen) <= 4
