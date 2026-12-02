"""Benchmark CLI: python scripts/bench.py {subset,kit,parse}"""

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


def cmd_kit(args):
    bench.write_kit(bench.load_bench(), bench.ROOT / "bench/kit")
    print(f"{len(bench.PROTOCOLS) * bench.N_LOTS} messages -> {bench.ROOT / 'bench/kit'}")


def cmd_parse(args):
    items = bench.load_bench()
    out_dir = bench.ROOT / "bench/outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for protocol in bench.PROTOCOLS:
        reply_dir = bench.ROOT / "bench/replies" / args.model / protocol
        if not reply_dir.is_dir():
            continue
        outputs, missing = bench.parse_protocol(reply_dir, items)
        out = out_dir / f"{args.model}__{protocol}.jsonl"
        out.write_text("".join(json.dumps({"id": i, "output": o}, ensure_ascii=False) + "\n" for i, o in outputs.items()),
                       encoding="utf-8")
        print(f"{protocol}: {len(outputs)}/{len(items)} outputs -> {out}")
        lots = bench.lots(items)
        for n, keys in missing.items():
            name = f"relance_lot_{n:02d}.txt"
            texts = {k: lots[n - 1][int(k) - 1]["text"] for k in keys}
            (reply_dir / name).write_text(bench.lot_message(protocol, texts) + "\n", encoding="utf-8")
            print(f"lot {n:02d} : manque {', '.join(keys)} → {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("subset", help="write the frozen 100-text subset").set_defaults(func=cmd_subset)
    sub.add_parser("kit", help="write the paste-ready lot messages").set_defaults(func=cmd_kit)
    p = sub.add_parser("parse", help="turn pasted replies into bench/outputs/<model>__<protocol>.jsonl")
    p.add_argument("--model", required=True)
    p.set_defaults(func=cmd_parse)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
