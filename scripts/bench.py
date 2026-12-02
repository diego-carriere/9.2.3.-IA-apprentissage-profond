"""Benchmark CLI: python scripts/bench.py subset"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lipogram import bench  # noqa: E402


def cmd_subset(args):
    rows = bench.select_bench(bench.eval_rows())
    bench.BENCH_FILE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} texts -> {bench.BENCH_FILE}\nsha256 {hashlib.sha256(bench.BENCH_FILE.read_bytes()).hexdigest()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("subset", help="write the frozen 100-text subset").set_defaults(func=cmd_subset)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
