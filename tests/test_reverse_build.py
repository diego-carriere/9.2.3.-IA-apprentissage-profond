import json
from collections import Counter

from lipogram.data_build import Teacher, TeacherError
from lipogram.reverse_build import (clean_runs, cut_passages, iter_pairs, make_sources, reverse_rows, reverse_system,
                                    rewrite_normal, split_blocks)

S1, S2, S3 = ("Un loup mort gisait sur un sol blanc.", "Son cri fit fuir tous nos gros bisons mous.",
              "Alors, un bon vizir sonnait un grand cor.")


def test_short_paragraph_merged_forward():
    p2 = "Puis il partit tout droit sur un logis lointain, sans un mot."
    assert cut_passages(["Il dit non.", p2], 8, 20) == ["Il dit non. " + p2]


def test_long_paragraph_packed_by_sentences():
    assert cut_passages([" ".join([S1, S2, S3])], 8, 20) == [f"{S1} {S2}", S3]


def test_drops_passages_with_e_or_ill_formed_or_duplicate():
    bad_e = "Pierre sut qu'il y avait un mot pour tout cela, mais il ne dit rien."
    no_end = "Il partit tout droit sur un logis lointain, sans un mot pour nous"
    assert cut_passages([bad_e, no_end, S1 + " " + S2, S1 + " " + S2], 8, 20) == [f"{S1} {S2}"]


def test_drops_ocr_garbage_with_digits_or_symbols():
    clean = "Alors, un bon vizir sonnait un grand cor sur un mont."
    assert cut_passages([clean], 8, 20) == [clean]                                  # control: the clean text passes
    assert cut_passages(["D) xbor& Of 1QRZ1jKAl1OH. " + clean], 8, 30) == []


def test_split_blocks_proportions_determinism_and_small_input():
    s = split_blocks(40, seed=1)
    assert Counter(s) == {"train": 36, "val": 2, "test": 2} and s == split_blocks(40, seed=1)
    assert set(split_blocks(5, seed=1)) == {"train"}


def test_make_sources_keeps_blocks_contiguous_and_ids_unique():
    items = make_sources([f"t{i}" for i in range(80)], block_size=20, seed=1, attribution="A, B (1999)")
    assert len({it["id"] for it in items}) == 80
    for b in range(4):
        assert len({it["split"] for it in items[b * 20:(b + 1) * 20]}) == 1
    assert items[0]["domain"] == "lipogramme_humain" and items[0]["attribution"] == "A, B (1999)"


SRC = [{"text": f"Un loup mort gisait sur un sol {i}.", "domain": "lipogramme_humain", "attribution": "A",
        "id": f"id{i}", "split": "train"} for i in range(4)]


def runner_for(answers_by_call):
    it = iter(answers_by_call)

    def run(system, prompt, model, effort):
        a = next(it)
        if isinstance(a, Exception):
            raise a
        return {"result": json.dumps(a)}
    return run


def test_system_prompt_has_no_lipogram_constraint_and_asks_json():
    s = reverse_system()
    assert "JSON" in s and "AUCUNE lettre" not in s


def test_rewrite_normal_rejects_copy_lipogram_and_missing(tmp_path):
    texts = [f"Un loup mort gisait sur un sol {i}." for i in range(1, 5)]
    answers = {"1": "Un loup est mort sur le sol.",      # kept
               "2": texts[1],                             # copy of the passage
               "3": "Un loup mort sur un sol blanc."}    # no « e » at all
    t = Teacher("m", tmp_path, 5, runner=runner_for([answers]))                # key "4" is absent
    assert rewrite_normal(t, texts) == ["Un loup est mort sur le sol.", None, None, None]


def test_reverse_rows_shape():
    rows = reverse_rows(SRC[:2], ["Un loup est mort.", None])
    assert rows == [{"id": "id0", "domain": "lipogramme_humain", "split": "train", "attribution": "A",
                     "source": "Un loup est mort.", "target": SRC[0]["text"], "repairs": 0, "origin": "human_lipogram"}]


def test_iter_pairs_skips_done_resumes_and_survives_teacher_error(tmp_path):
    ok = {"1": "Réécriture un.", "2": "Réécriture deux."}
    t = Teacher("m", tmp_path, 5, runner=runner_for([ok, TeacherError("rate limit"), TeacherError("rate limit")]))
    batches = list(iter_pairs(SRC, done_ids={"id0"}, teacher=t, batch_size=2))
    assert [[r["id"] for r in b] for b in batches] == [["id1", "id2"]]   # batch 2 (id3) failed, batch 1 kept


def test_generated_files_are_git_ignored():
    import subprocess
    for f in ("data/processed/reverse_sources.jsonl", "data/processed/rewrites_reverse.jsonl", "data/cache/ocr/p001_L.txt"):
        assert subprocess.run(["git", "check-ignore", "-q", f]).returncode == 0, f


def load_script():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_reverse
    return build_reverse


def test_ocr_command_writes_sources_with_attribution_and_reports(tmp_path, monkeypatch, capsys):
    import argparse
    br = load_script()
    pages = ["Un loup mort gisait sur un sol blanc. Son cri fit fuir tous nos gros bisons mous.",
             "Alors, un bon vizir sonnait un grand cor sur un mont.",
             "Alors, un bon vizir autait un grand cor sur un mont."]            # « autait »: a misread, not a word
    seen = {}
    monkeypatch.setattr(br, "ocr_pdf", lambda *a, **k: seen.update(k) or pages)
    args = argparse.Namespace(pdf="x.pdf", attribution="A, B (1999)", first_page=1, last_page=1, cache=str(tmp_path / "c"),
                              block_size=20, seed=1, page_alert=0.02, tessdata_dir="/m")
    br.cmd_ocr(args, tmp_path / "reverse_sources.jsonl")
    rows = [json.loads(line) for line in (tmp_path / "reverse_sources.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["attribution"] for r in rows] == ["A, B (1999)"] * 2 and {r["domain"] for r in rows} == {"lipogramme_humain"}
    out = capsys.readouterr().out
    assert "2 passages" in out and "1 sentences dropped" in out
    assert {"e", "é", "È", "œ"} <= set(seen["blacklist"]) and str(seen["tessdata_dir"]) == "/m"   # tesseract may not output an « e »


def test_pairs_command_appends_to_reverse_journal_and_resumes(tmp_path):
    import argparse
    br = load_script()
    (tmp_path / "reverse_sources.jsonl").write_text("".join(json.dumps(s) + "\n" for s in SRC[:3]), encoding="utf-8")
    answers = {"1": "Réécriture un.", "2": "Réécriture deux.", "3": "Réécriture trois."}
    teacher = Teacher("m", tmp_path / "cache", 5, runner=runner_for([answers]))     # a 2nd call would raise StopIteration
    br.cmd_pairs(argparse.Namespace(limit=None), teacher, tmp_path)
    journal = tmp_path / "rewrites_reverse.jsonl"
    assert [json.loads(line)["id"] for line in journal.read_text(encoding="utf-8").splitlines()] == ["id0", "id1", "id2"]
    br.cmd_pairs(argparse.Namespace(limit=None), teacher, tmp_path)                  # everything done: nothing added
    assert len(journal.read_text(encoding="utf-8").splitlines()) == 3 and teacher.calls == 1


def test_lipogram_prose_is_not_rejected_for_lacking_french_function_words():
    # « le, de, et, que, ne, se, elle… » all contain an « e »: the book's French has almost none of them.
    t = "Boris Marlu fumait son cigarillo, nuit confondu, dont l'astral pouvoir tourna Kamila, Maury, Bonuso, Ilia, Lukas."
    assert cut_passages([t], 8, 30) == [t]


def test_clean_runs_cuts_around_a_rejected_sentence_instead_of_losing_the_paragraph():
    bad = "Alors, un bon vizir autait un grand cor."
    runs = clean_runs([f"{S1} {S2} {bad} {S3}"], lambda s: "autait" not in s)
    assert runs == [f"{S1} {S2}", S3]
    assert clean_runs([S1], lambda s: True) == [S1]


def test_rerunning_ocr_keeps_the_split_of_passages_already_known(tmp_path, monkeypatch):
    import argparse
    br = load_script()
    page = "Un loup mort gisait sur un sol blanc. Son cri fit fuir tous nos gros bisons mous."
    monkeypatch.setattr(br, "ocr_pdf", lambda *a, **k: [page])
    out = tmp_path / "reverse_sources.jsonl"
    known = make_sources([page], 20, 1, "A")[0]
    out.write_text(json.dumps({**known, "split": "val"}) + "\n", encoding="utf-8")      # an earlier run put it in val
    args = argparse.Namespace(pdf="x.pdf", attribution="A", first_page=1, last_page=1, cache=str(tmp_path / "c"),
                              block_size=20, seed=1, page_alert=0.02, tessdata_dir=None)
    br.cmd_ocr(args, out)
    assert json.loads(out.read_text(encoding="utf-8").splitlines()[0])["split"] == "val"


def test_pairs_warns_about_journal_rows_whose_source_is_gone(tmp_path, capsys):
    import argparse
    br = load_script()
    (tmp_path / "reverse_sources.jsonl").write_text(json.dumps(SRC[0]) + "\n", encoding="utf-8")
    stale = {"id": "gone", "origin": "human_lipogram", "repairs": 0, "source": "s", "target": "t", "split": "train",
             "domain": "d", "attribution": "A"}
    (tmp_path / "rewrites_reverse.jsonl").write_text(json.dumps(stale) + "\n", encoding="utf-8")
    teacher = Teacher("m", tmp_path / "cache", 5, runner=runner_for([{"1": "Réécriture."}]))
    br.cmd_pairs(argparse.Namespace(limit=None), teacher, tmp_path)
    assert "1 journal rows without a source" in capsys.readouterr().out
