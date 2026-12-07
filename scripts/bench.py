"""Benchmark CLI: python scripts/bench.py {subset,kit,parse,baselines,claude,gen,score,table}"""

import argparse
import hashlib
import json
import statistics
import sys
from datetime import datetime
from functools import partial
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lipogram import bench  # noqa: E402
from lipogram.data_build import claude_cli  # noqa: E402
from lipogram.generate import generate, load  # noqa: E402
from lipogram.rerank import best_of_n, candidate_rows  # noqa: E402
from lipogram.metrics import EMBEDDER, fluency, grammar_per_100w, load_embedder, load_grammar_tool, sem_sim  # noqa: E402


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


def cmd_baselines(args):
    items = bench.load_bench()
    out_dir = bench.ROOT / "bench/outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, outputs in bench.baseline_outputs(items).items():
        out = out_dir / f"{name}.jsonl"
        out.write_text("".join(json.dumps({"id": i, "output": o}, ensure_ascii=False) + "\n" for i, o in outputs.items()),
                       encoding="utf-8")
        print(f"{len(outputs)} outputs -> {out}")
    print(f"part des mots avec un caractère interdit : {100 * bench.forbidden_word_share(items):.1f} %")


def cmd_claude(args):
    reply_dir = bench.ROOT / "bench/replies/opus-5.5" / args.protocol
    n = bench.run_claude(bench.load_bench(), args.protocol, reply_dir, partial(claude_cli, timeout=5400), args.lots)
    print(f"{n} new call(s) -> {reply_dir}")


def cmd_gen(args):
    cfg = yaml.safe_load((bench.ROOT / "configs/bench.yaml").read_text(encoding="utf-8"))
    spec, variant = cfg["local_models"][args.model], cfg["variants"][args.variant]
    model, tok, mask = load(spec["hf"], spec["dtype"], spec["load_in_4bit"])
    use_mask = mask if variant["mask"] else None
    fewshot, n, no_repeat = spec.get("fewshot", True), variant.get("n", 1), variant.get("no_repeat_output", 0)
    sel = cfg["select_embedder"] if n > 1 else None
    if sel:  # best-of-n: chosen with another embedder than e5 (which scores) and the generating model's fluency
        sel_embedder = load_embedder(sel["name"])
        tok.pad_token = tok.pad_token or tok.eos_token  # fluency pads; Mistral and Llama 3.1 have no pad token

    def gen_one(i, item):
        cands = generate(model, tok, item["text"], use_mask, n=n, num_beams=variant["num_beams"], seed=cfg["seed"] + i,
                         fewshot=fewshot, no_repeat_output=no_repeat, **cfg["generation"])
        if not sel:
            return cands[0]
        best = best_of_n(candidate_rows(item, cands, model, tok, sel_embedder, floor=sel["floor"]), strict=use_mask is not None)
        return {"text": best["output"], "truncated": best["degenerate"] == "truncated"}

    out = bench.ROOT / "bench/outputs" / f"{args.model}__{args.variant}.jsonl"
    secs = bench.run_gen(bench.load_bench(), out, gen_one, args.limit)
    meta = {"hf": spec["hf"], "variant": args.variant, "sec_per_text": statistics.fmean(secs) if secs else None,
            "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None,
            "mask_forbidden_frac": mask.float().mean().item(), "date": datetime.now().isoformat(timespec="seconds"),
            "n": n, "num_beams": variant["num_beams"], "no_repeat_output": no_repeat, "fewshot": fewshot,
            "select_embedder": sel["name"] if sel else None,
            "n_done": len(bench.load_jsonl(out))}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{len(secs)} new text(s), {meta['n_done']} done -> {out}")


def cmd_score(args):
    root = bench.ROOT
    cfg = yaml.safe_load((root / "configs/bench.yaml").read_text(encoding="utf-8"))
    min_sim = yaml.safe_load((root / "configs/data.yaml").read_text(encoding="utf-8"))["filter"]["min_sem_sim"]
    ref = args.ref or cfg["reference_lm"]
    files = sorted((root / "bench/outputs").glob(f"{args.only}.jsonl"))
    if not files:
        sys.exit(f"no bench/outputs/{args.only}.jsonl to score")
    by_file = {f: {r["id"]: r for r in bench.load_jsonl(f)} for f in files}
    # LanguageTool (Java, ~1 GB) runs and closes before the LM loads: both at once do not fit in 6 GB of RAM
    texts = sorted({o["output"] for outs in by_file.values() for o in outs.values() if o.get("output", "").strip()})
    tool = load_grammar_tool()
    try:
        gm = dict(zip(texts, grammar_per_100w(texts, tool)))
    finally:
        tool.close()
    print(f"grammar: {len(texts)} distinct outputs checked")
    tok = AutoTokenizer.from_pretrained(ref)
    tok.pad_token = tok.pad_token or tok.eos_token
    kw = {"dtype": torch.bfloat16, "device_map": {"": 0}} if torch.cuda.is_available() else {"dtype": torch.bfloat16}
    model = AutoModelForCausalLM.from_pretrained(ref, **kw).eval()
    embedder = load_embedder(EMBEDDER)
    items = bench.load_bench()
    out_dir = root / "bench/scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    for f, outputs in by_file.items():
        rows = bench.score_items(items, outputs, lambda s, o: sem_sim(s, o, embedder), lambda t: fluency(t, model, tok),
                                 lambda t: [gm[x] for x in t])
        res = {"ref": ref, "overall": bench.aggregate(rows, min_sim),
               "by_kind": {k: bench.aggregate([r for r in rows if r["kind"] == k], min_sim) for k in bench.KINDS}}
        (out_dir / f"{f.stem}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        (out_dir / f"{f.stem}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{f.stem}: {len(outputs)}/{len(items)} outputs, success_rate {res['overall']['success_rate']:.3f}")


def cmd_table(args):
    root = bench.ROOT / "bench"
    scores = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted((root / "scores").glob("*.json"))}
    metas = {f.name.removesuffix(".meta.json"): json.loads(f.read_text(encoding="utf-8")) for f in sorted((root / "outputs").glob("*.meta.json"))}
    gatsby = root / "gatsby_reference.md"
    md = bench.render_table(scores, metas, gatsby.read_text(encoding="utf-8") if gatsby.exists() else "")
    (root / "table.md").write_text(md, encoding="utf-8")
    print(f"{len(scores)} run(s) -> {root / 'table.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("subset", help="write the frozen 100-text subset").set_defaults(func=cmd_subset)
    sub.add_parser("kit", help="write the paste-ready lot messages").set_defaults(func=cmd_kit)
    p = sub.add_parser("parse", help="turn pasted replies into bench/outputs/<model>__<protocol>.jsonl")
    p.add_argument("--model", required=True)
    p.set_defaults(func=cmd_parse)
    sub.add_parser("baselines", help="write the original / e-delete reference outputs").set_defaults(func=cmd_baselines)
    p = sub.add_parser("claude", help="send the lots to Claude Opus via `claude -p` (cached per lot)")
    p.add_argument("--protocol", required=True, choices=bench.PROTOCOLS)
    p.add_argument("--lots", type=int, nargs="+", help="lot numbers to run (default: all)")
    p.set_defaults(func=cmd_claude)
    p = sub.add_parser("gen", help="generate with a local model (resumable) -> bench/outputs/<model>__<variant>.jsonl")
    p.add_argument("--model", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_gen)
    p = sub.add_parser("score", help="score every bench/outputs/*.jsonl -> bench/scores/")
    p.add_argument("--ref", help="fluency reference LM (default: reference_lm of configs/bench.yaml)")
    p.add_argument("--only", default="*", help="glob on output names, e.g. 'opus-5.5__*' (default: all)")
    p.set_defaults(func=cmd_score)
    sub.add_parser("table", help="write bench/table.md from bench/scores").set_defaults(func=cmd_table)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
