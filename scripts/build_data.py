"""Mode A training data.

python scripts/build_data.py corpus                 # sources -> data/processed/sources.jsonl
python scripts/build_data.py pairs --limit 50       # rewrite the next 50 NEW sources -> data/processed/rewrites.jsonl -> sft/*.jsonl
python scripts/build_data.py pairs --limit 50 --journal alice   # same, but append to data/processed/rewrites_alice.jsonl
python scripts/build_data.py pairs --limit 0        # no teacher call: re-filter the journal into sft/*.jsonl
python scripts/build_data.py repair                 # one more repair round for fixable rejects (« e », word, length)

The journal is every data/processed/rewrites*.jsonl merged by id: each person writes only to their own file (--journal NAME),
so git never has two people appending to the same file. `pairs` is resumable: sources already in the journal are skipped, and every teacher answer is cached on disk.
It stops cleanly at teacher.max_calls or on a teacher error (e.g. subscription rate limit).
"""

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lipogram.data_build import (BudgetExceeded, Teacher, TeacherError, clean_corpus, gutenberg_sources,  # noqa: E402
                                 needs_repair, rejection_reason, repair_rounds, rewrite_batch, teacher_system,
                                 wikipedia_sources)
from lipogram.metrics import len_ratio, load_embedder, sem_sim  # noqa: E402
from lipogram.reverse_build import ORIGIN as HUMAN_ORIGIN  # noqa: E402
from lipogram.rules import is_lipogram  # noqa: E402

SOURCES = Path("data/processed/sources.jsonl")
SFT = Path("data/processed/sft")
# Every rewrite the teacher was paid for, one row per source id, spread over rewrites*.jsonl (one file per person).
# A prompt/lexicon change misses the cache, so done sources are read from here and never sent again.
PROCESSED = Path("data/processed")
JOURNAL = PROCESSED / "rewrites.jsonl"  # default write target: the owner's file
JOURNAL_KEYS = ("id", "domain", "split", "attribution")


def eval_rows() -> list[dict]:
    return [json.loads(line) for f in sorted(Path("data/eval").glob("*.jsonl")) for line in f.open(encoding="utf-8")]


def build_corpus(cfg: dict) -> None:
    c = cfg["corpus"]
    eval_books = {r["source"]["gutenberg_id"] for r in eval_rows()}
    clash = eval_books & {b["id"] for b in c["gutenberg_books"]}
    assert not clash, f"eval books must never be used for training: {clash}"
    rng = random.Random(c["seed"])
    items = gutenberg_sources(c["gutenberg_books"], rng, c["min_words"], c["max_words"], c["para_share"])
    items += wikipedia_sources(c["wikipedia_n"], rng, c["min_words"], c["max_words"])
    rng.shuffle(items)
    kept, dropped = clean_corpus(items, [r["text"] for r in eval_rows()])
    SOURCES.parent.mkdir(parents=True, exist_ok=True)
    SOURCES.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    print(f"{len(items)} raw -> {len(kept)} kept; dropped {dict(dropped)}; "
          f"splits {dict(Counter(r['split'] for r in kept))}; domains {dict(Counter(r['domain'] for r in kept))}")


def journal_file(name: str | None) -> Path:
    return PROCESSED / f"rewrites_{name}.jsonl" if name else JOURNAL


def load_journal(directory: Path = PROCESSED) -> dict[str, dict]:
    """Merge every rewrites*.jsonl by id. A repaired row (higher `repairs`) beats the version it replaces, whatever
    file it sits in; on a tie the later file wins."""
    journal: dict[str, dict] = {}
    for f in sorted(directory.glob("rewrites*.jsonl")):
        for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()):
            if r["id"] not in journal or r["repairs"] >= journal[r["id"]]["repairs"]:
                journal[r["id"]] = r
    return journal


def make_teacher(t: dict) -> Teacher:
    return Teacher(t["model"], Path(t["cache_dir"]), t["max_calls"], t.get("effort", "low"))


def len_bounds(f: dict) -> tuple[float, float]:
    return f["len_ratio_min"], f["len_ratio_max"]


def build_pairs(cfg: dict, limit: int | None, out: Path = JOURNAL) -> None:
    t, bounds = cfg["teacher"], len_bounds(cfg["filter"])
    journal = load_journal()
    sources = [s for s in map(json.loads, SOURCES.open(encoding="utf-8")) if s["id"] not in journal][:limit]  # limit = new sources
    teacher = make_teacher(t)
    n_new, stop_reason = 0, None
    batches = [sources[i:i + t["batch_size"]] for i in range(0, len(sources), t["batch_size"])]
    workers = t.get("workers", 1)
    with ThreadPoolExecutor(workers) as pool, out.open("a", encoding="utf-8") as jf:
        for w in range(0, len(batches), workers):  # a window of concurrent batches; results kept in order
            window = batches[w:w + workers]
            futures = [pool.submit(rewrite_batch, teacher, [s["text"] for s in b], t["max_repairs"], bounds) for b in window]
            for b, fut in zip(window, futures):
                try:
                    outs = fut.result()
                except (BudgetExceeded, TeacherError) as e:
                    stop_reason = stop_reason or str(e)
                    continue
                if stop_reason is None:  # keep a contiguous prefix: nothing after the first failed batch
                    rows = [{**{k: s[k] for k in JOURNAL_KEYS}, **o} for s, o in zip(b, outs)]
                    jf.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
                    jf.flush()
                    journal.update((r["id"], r) for r in rows)
                    n_new += len(rows)
            if stop_reason:
                print(f"stopped at batch {w}: {stop_reason}", file=sys.stderr)
                break
            print(f"{n_new}/{len(sources)} rewritten ({teacher.calls} new teacher calls)", flush=True)
    write_sft(list(journal.values()), cfg["filter"], teacher, stop_reason)


def repair_candidates(journal: dict[str, dict], bounds: tuple[float, float]) -> list[dict]:
    """Rows the teacher may rewrite. A human-written target (reverse direction) is the ground truth: never touched."""
    return [r for r in journal.values()
            if r.get("origin") != HUMAN_ORIGIN and needs_repair(r["source"], r["target"], bounds)]


def repair_journal(cfg: dict, out: Path = JOURNAL) -> None:
    """One extra repair round for journal rows the filter would reject for a fixable reason (« e », unknown word,
    length): ~425 thinking tokens per row, several times cheaper than a kept pair from a new source."""
    t, bounds = cfg["teacher"], len_bounds(cfg["filter"])
    journal = load_journal()
    todo = repair_candidates(journal, bounds)
    teacher, system = make_teacher(t), teacher_system()
    batches = [todo[i:i + t["batch_size"]] for i in range(0, len(todo), t["batch_size"])]
    stop_reason, fixed = None, []
    with ThreadPoolExecutor(t.get("workers", 1)) as pool:
        futures = [pool.submit(repair_rounds, teacher, system, [r["source"] for r in b], [r["target"] or None for r in b],
                               [r["repairs"] for r in b], 1, bounds) for b in batches]
        for b, fut in zip(batches, futures):
            try:
                outs = fut.result()
            except (BudgetExceeded, TeacherError) as e:
                stop_reason = stop_reason or str(e)
                continue
            fixed += [{**r, **o} for r, o in zip(b, outs) if o["repairs"] > r["repairs"]]
    # Appended to our own file, never to the file the row came from: other people's files stay untouched.
    with out.open("a", encoding="utf-8") as jf:
        jf.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in fixed))
    journal.update((r["id"], r) for r in fixed)
    print(f"{len(todo)} rows sent to repair ({teacher.calls} new teacher calls)", file=sys.stderr)
    write_sft(list(journal.values()), cfg["filter"], teacher, stop_reason)


def write_sft(done: list[dict], f: dict, teacher: Teacher, stop_reason: str | None) -> None:
    """Filter every journal row into the SFT splits: free to re-run after any filter change."""
    embedder = load_embedder()
    sims = sem_sim([d["source"] for d in done], [d["target"] for d in done], embedder) if done else []
    kept, rejected = {"train": [], "val": [], "test": []}, []
    for d, s in zip(done, sims):
        reason = rejection_reason(d["source"], d["target"], s, f)
        row = {"id": d["id"], "source": d["source"], "target": d["target"],
               "meta": {"origin": d.get("origin", "teacher"), "sem_sim": round(s, 4), "len_ratio": round(len_ratio(d["source"], d["target"]), 4),
                        "domain": d["domain"], "repairs": d["repairs"], "attribution": d["attribution"]}}
        (rejected.append({**row, "reason": reason}) if reason else kept[d["split"]].append(row))

    SFT.mkdir(parents=True, exist_ok=True)
    for split, rows in kept.items():
        (SFT / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (SFT / "rejected.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rejected), encoding="utf-8")
    needed = [d for d in done if d["repairs"] > 0]
    report = {
        "rewritten": len(done), "kept": sum(map(len, kept.values())), "kept_by_split": {k: len(v) for k, v in kept.items()},
        "rejected_by_reason": dict(Counter(r["reason"] for r in rejected)),
        "lipogram_first_try": len(done) - len(needed),
        "needed_repair": len(needed), "repair_success": sum(is_lipogram(d["target"]) for d in needed),
        "new_teacher_calls": teacher.calls,
        "indicative_cost_usd_not_billed": round(teacher.indicative_cost, 4),
        "thinking_tokens_this_run": teacher.thinking,
        "sem_sim": {"min": min(sims, default=None), "mean": sum(sims) / len(sims) if sims else None},
        "stop_reason": stop_reason,
    }
    (SFT / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["corpus", "pairs", "repair"])
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--journal", help="your name: write to data/processed/rewrites_<name>.jsonl instead of rewrites.jsonl")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = journal_file(args.journal)
    {"corpus": lambda: build_corpus(cfg), "pairs": lambda: build_pairs(cfg, args.limit, out),
     "repair": lambda: repair_journal(cfg, out)}[args.step]()


if __name__ == "__main__":
    main()
