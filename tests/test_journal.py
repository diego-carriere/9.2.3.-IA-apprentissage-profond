import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_data import journal_file, load_journal  # noqa: E402


def write(path, *rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_merges_files_and_repaired_row_wins_whatever_the_file_order(tmp_path):
    write(tmp_path / "rewrites.jsonl", {"id": "a", "repairs": 0, "target": "old"}, {"id": "b", "repairs": 0, "target": "b"})
    write(tmp_path / "rewrites_zoe.jsonl", {"id": "c", "repairs": 1, "target": "c"})
    write(tmp_path / "rewrites_alice.jsonl", {"id": "c", "repairs": 2, "target": "c fixed"})  # sorts before zoe's stale c
    write(tmp_path / "rewrites_bob.jsonl", {"id": "a", "repairs": 1, "target": "new"})
    (tmp_path / "rewrites_bob.tmp").write_text("not json")
    j = load_journal(tmp_path)
    assert {k: v["target"] for k, v in j.items()} == {"a": "new", "b": "b", "c": "c fixed"}


def test_empty_directory_and_file_names(tmp_path):
    assert load_journal(tmp_path) == {}
    assert journal_file(None).name == "rewrites.jsonl" and journal_file("zoe").name == "rewrites_zoe.jsonl"


def test_human_lipogram_rows_are_never_repair_candidates():
    from build_data import repair_candidates
    bad = {"source": "Un chat dort.", "target": "Le chat dort.", "repairs": 0}          # « e » in target: fixable normally
    j = {"a": {**bad, "id": "a"}, "b": {**bad, "id": "b", "origin": "human_lipogram"}}
    assert [r["id"] for r in repair_candidates(j, (0.7, 1.3))] == ["a"]
