"""Frozen 100-text benchmark subset of the eval set (stratified: 60 phrases, 25 paragraphes, 15 pieges)."""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH_FILE = ROOT / "data/eval/bench100.jsonl"
BENCH_SEED = 20261202
KINDS = ["phrases", "paragraphes", "pieges"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def eval_rows() -> list[dict]:
    return [r for k in KINDS for r in load_jsonl(ROOT / f"data/eval/{k}.jsonl")]


def select_bench(rows: list[dict], seed: int = BENCH_SEED) -> list[dict]:
    rng = random.Random(seed)
    by_kind = {k: [r for r in rows if r["kind"] == k] for k in KINDS}
    out = []
    for kind, n in (("phrases", 12), ("paragraphes", 5)):
        for genre in sorted({r["genre"] for r in by_kind[kind]}):
            out += rng.sample([r for r in by_kind[kind] if r["genre"] == genre], n)
    out += rng.sample(by_kind["pieges"], 15)
    return sorted(out, key=lambda r: (KINDS.index(r["kind"]), r["id"]))


def load_bench(path: Path = BENCH_FILE) -> list[dict]:
    return load_jsonl(path)
