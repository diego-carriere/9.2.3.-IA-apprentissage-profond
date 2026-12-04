import hashlib
import json
import math
from collections import Counter

import pytest
from lipogram import bench
from lipogram.rules import is_lipogram

def test_select_bench_is_stratified_and_deterministic():
    rows = bench.eval_rows()
    sel = bench.select_bench(rows)
    assert sel == bench.select_bench(rows) and len(sel) == 100 and len({r["id"] for r in sel}) == 100
    kinds = Counter(r["kind"] for r in sel)
    assert kinds == {"phrases": 60, "paragraphes": 25, "pieges": 15}
    assert set(Counter(r["genre"] for r in sel if r["kind"] == "phrases").values()) == {12}
    assert set(Counter(r["genre"] for r in sel if r["kind"] == "paragraphes").values()) == {5}
    assert all(r in rows for r in sel)                               # identical to the frozen rows
    assert [r["kind"] for r in sel] == sorted((r["kind"] for r in sel), key=["phrases", "paragraphes", "pieges"].index)

BENCH_SHA256 = "366a61f7835665a0fd8255d452e583b9c6b8d89e8f837fcf22b38dd86f887908"

def test_bench_file_is_frozen():
    assert hashlib.sha256(bench.BENCH_FILE.read_bytes()).hexdigest() == BENCH_SHA256
    assert bench.load_bench() == bench.select_bench(bench.eval_rows())


def _payload(msg):  # the JSON object is the message's last block
    return json.loads(msg[msg.rindex("\n\n{") + 2:])

def test_lots_mix_kinds():
    ls = bench.lots(bench.load_bench())
    assert len(ls) == 10 and all(len(l) == 10 for l in ls)
    assert [Counter(r["kind"] for r in l) for l in ls[:5]] == [{"phrases": 6, "paragraphes": 3, "pieges": 1}] * 5
    assert [Counter(r["kind"] for r in l) for l in ls[5:]] == [{"phrases": 6, "paragraphes": 2, "pieges": 2}] * 5

def test_lot_message_protocols():
    texts = {"1": "Le chat.", "2": "Ligne un\nLigne deux"}
    zero, few = bench.lot_message("zero-shot", texts), bench.lot_message("few-shot", texts)
    assert "Exemples :" not in zero and "Exemples :" in few
    assert "Tu réponds uniquement par le texte réécrit" not in zero
    assert _payload(zero) == texts and _payload(few) == texts
    with pytest.raises(ValueError):
        bench.lot_message("one-shot", texts)

def test_reask_keeps_original_keys():
    assert list(_payload(bench.lot_message("zero-shot", {"3": "a", "7": "b"}))) == ["3", "7"]

def test_kit_parse_round_trip(tmp_path):
    items = bench.load_bench()
    bench.write_kit(items, tmp_path / "kit")
    assert len(list((tmp_path / "kit" / "few-shot").glob("lot_*.txt"))) == 10
    ls, rd = bench.lots(items), tmp_path / "replies"
    rd.mkdir()
    ans = lambda lot, keys: {k: f"sortie {lot[int(k) - 1]['id']}\nsuite" for k in keys}
    all_keys = [str(k) for k in range(1, 11)]
    (rd / "lot_01.txt").write_text("```json\n" + json.dumps(ans(ls[0], all_keys), ensure_ascii=False) + "\n```")
    (rd / "lot_02.txt").write_text(json.dumps(ans(ls[1], [k for k in all_keys if k not in ("3", "7")])))
    (rd / "lot_02_b.txt").write_text("Voici :\n" + json.dumps(ans(ls[1], ["3", "7"])))
    (rd / "lot_03.txt").write_text("Désolé, je ne peux pas répondre.")
    outputs, missing = bench.parse_protocol(rd, items)
    assert len(outputs) == 20 and outputs[ls[1][2]["id"]] == f"sortie {ls[1][2]['id']}\nsuite"
    assert 1 not in missing and 2 not in missing and missing[3] == all_keys and set(missing) == set(range(3, 11))


def test_run_claude_writes_replies_and_caches(tmp_path):
    items, calls = bench.load_bench(), []
    def runner(system, prompt, model, effort):
        calls.append((system, prompt, model, effort))
        return {"result": '{"1": "x"}', "total_cost_usd": 0.5, "modelUsage": {"claude-opus-5-5": {}}}
    assert bench.run_claude(items, "few-shot", tmp_path, runner, lot_numbers=[1]) == 1
    texts = {str(i + 1): r["text"] for i, r in enumerate(bench.lots(items)[0])}
    assert calls == [(bench.CLAUDE_SYSTEM, bench.lot_message("few-shot", texts), "opus", "high")]
    assert (tmp_path / "lot_01.txt").read_text() == '{"1": "x"}'
    log = [json.loads(l) for l in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert log[0]["lot"] == 1 and log[0]["total_cost_usd"] == 0.5 and "modelUsage" in log[0]
    assert bench.run_claude(items, "few-shot", tmp_path, runner, lot_numbers=[1]) == 0   # cached


def test_run_gen_resumes_and_repairs_partial_line(tmp_path):
    items, out, seen = bench.load_bench()[:3], tmp_path / "o.jsonl", []
    out.write_text(json.dumps({"id": items[0]["id"], "output": "a", "truncated": False}) + '\n{"id": "phra')
    def gen_one(i, item):
        seen.append(i)
        return {"text": f"t{i}", "truncated": False}
    assert len(bench.run_gen(items, out, gen_one)) == 2 and seen == [1, 2]
    assert [json.loads(l)["id"] for l in out.read_text().splitlines()] == [r["id"] for r in items]


def test_run_gen_limit(tmp_path):
    items, seen = bench.load_bench(), []
    bench.run_gen(items, tmp_path / "o.jsonl", lambda i, it: seen.append(i) or {"text": "x", "truncated": False}, limit=3)
    assert seen == [0, 1, 2]


def test_run_gen_keeps_valid_lines_and_unicode_separators(tmp_path):
    items, out, seen = bench.load_bench()[:4], tmp_path / "o.jsonl", []
    row = lambda it, o: json.dumps({"id": it["id"], "output": o, "truncated": False}, ensure_ascii=False)
    sep = "a b c\u0085d"
    out.write_text(row(items[0], sep) + "\n{bad\n" + row(items[1], "b") + "\n")
    def gen_one(i, item):
        seen.append(i)
        return {"text": "n", "truncated": False}
    bench.run_gen(items, out, gen_one)
    assert seen == [2, 3]
    assert [json.loads(l)["output"] for l in out.read_text(encoding="utf-8").split("\n")[:-1]] == [sep, "b", "n", "n"]
    assert [r["id"] for r in bench.load_jsonl(out)] == [r["id"] for r in items]


def test_score_counts_missing_and_empty_as_failure():
    items = bench.load_bench()[:3]
    outs = {items[0]["id"]: {"output": "Un chat dort sur un divan."}, items[1]["id"]: {"output": "  "}}
    rows = bench.score_items(items, outs, lambda s, o: [0.9] * len(o), lambda t: [-2.0] * len(t))
    assert [r["lipogram"] for r in rows] == [True, False, False]
    assert [r["degenerate"] for r in rows][1:] == ["empty", "missing"] and rows[2]["sem_sim"] == 0.0
    assert math.isnan(rows[1]["fluency"])
    agg = bench.aggregate(rows, 0.25)
    assert agg["lipogram_rate"] == agg["success_rate"] == 1 / 3


def test_score_rejects_unknown_ids():
    with pytest.raises(ValueError):
        bench.score_items(bench.load_bench()[:3], {"nope": {"output": "x"}}, lambda s, o: [], lambda t: [])


def test_render_table_has_three_tables_and_appendix():
    agg = {"success_rate": 0.5, "lipogram_rate": 1.0, "sem_sim_mean": 0.4, "fluency_mean": float("nan"),
           "oov_rate_mean": 0.01, "len_in_range": 0.9, "degenerate_rate": 0.0}
    sc = {"ref": "croissantllm/CroissantLLMBase", "overall": agg, "by_kind": {k: agg for k in ("phrases", "paragraphes", "pieges")}}
    md = bench.render_table({"mistral-7b__masque": sc, "opus-5.5__few-shot": sc},
                            {"mistral-7b__masque": {"mask_forbidden_frac": 0.3, "sec_per_text": 4.2, "peak_vram_gb": None}},
                            appendix="## Gatsby")
    assert "mistral-7b / masque" in md and "opus-5.5 / few-shot" in md and "—" in md
    assert md.count("| opus-5.5 / few-shot |") == 2                    # tables 1 and 2, not the local-only table 3
    assert md.rstrip().endswith("## Gatsby") and "croissantllm/CroissantLLMBase" in md


def test_baseline_outputs():
    items = bench.load_bench()
    out = bench.baseline_outputs(items)
    assert set(out) == {"original__copie", "e-delete__suppression"}
    assert out["original__copie"] == {it["id"]: it["text"] for it in items}
    assert all(is_lipogram(t) for t in out["e-delete__suppression"].values())
    assert list(out["e-delete__suppression"]) == [it["id"] for it in items]


def test_forbidden_word_share():
    assert bench.forbidden_word_share([{"text": "Le chat dort"}]) == pytest.approx(1 / 3)


def test_bootstrap_ci():
    vals = [0.0] * 40 + [1.0] * 60
    lo, hi = bench.bootstrap_ci(vals)
    assert lo <= 0.6 <= hi and hi - lo < 0.25
    assert bench.bootstrap_ci(vals) == (lo, hi)                       # déterministe
    assert bench.bootstrap_ci([0.3] * 10) == pytest.approx((0.3, 0.3))
    assert all(math.isnan(x) for x in bench.bootstrap_ci([]))


def test_aggregate_has_ci():
    items = bench.load_bench()[:20]
    outs = {it["id"]: {"output": "Un chat dort sur un divan."} for it in items[:12]}
    agg = bench.aggregate(bench.score_items(items, outs, lambda s, o: [0.9] * len(o), lambda t: [-2.0] * len(t)), 0.25)
    lo, hi = agg["success_rate_ci"]
    assert lo <= agg["success_rate"] <= hi and len(agg["sem_sim_mean_ci"]) == 2


def test_render_table_shows_ci():
    agg = {"success_rate": 0.5, "success_rate_ci": [0.4, 0.6], "lipogram_rate": 1.0, "sem_sim_mean": 0.4,
           "sem_sim_mean_ci": [0.35, 0.45], "fluency_mean": -2.0, "oov_rate_mean": 0.01, "len_in_range": 0.9,
           "degenerate_rate": 0.0}
    sc = {"ref": "r", "overall": agg, "by_kind": {k: agg for k in bench.KINDS}}
    assert "0.500 [0.400–0.600]" in bench.render_table({"m__v": sc}, {})


def test_render_table_tolerates_old_scores():
    agg = {"success_rate": 0.5, "lipogram_rate": 1.0, "sem_sim_mean": 0.4, "fluency_mean": -2.0,
           "oov_rate_mean": 0.01, "len_in_range": 0.9, "degenerate_rate": 0.0}
    sc = {"ref": "r", "overall": agg, "by_kind": {k: agg for k in bench.KINDS}}
    md = bench.render_table({"m__v": sc}, {})
    assert "| m / v | 0.500 |" in md                                    # pas d'intervalle, pas de plantage


def test_score_items_grammar_only_live_outputs():
    items = bench.load_bench()[:3]
    outs = {items[0]["id"]: {"output": "Un chat dort."}, items[1]["id"]: {"output": "  "}}
    seen = []
    gm = lambda t: (seen.extend(t), [2.5] * len(t))[1]
    rows = bench.score_items(items, outs, lambda s, o: [0.9] * len(o), lambda t: [-2.0] * len(t), gm)
    assert seen == ["Un chat dort."] and rows[0]["gm_100w"] == 2.5
    assert math.isnan(rows[1]["gm_100w"]) and math.isnan(rows[2]["gm_100w"])
    assert bench.aggregate(rows, 0.25)["gm_100w_mean"] == 2.5


def test_score_items_without_grammar_unchanged():
    items = bench.load_bench()[:1]
    rows = bench.score_items(items, {items[0]["id"]: {"output": "Un chat."}}, lambda s, o: [0.9], lambda t: [-2.0])
    assert math.isnan(rows[0]["gm_100w"])
