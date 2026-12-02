"""Frozen 100-text benchmark subset of the eval set (stratified: 60 phrases, 25 paragraphes, 15 pieges)."""

import json
import random
import sys
from pathlib import Path

from lipogram.data_build import PROMPTS_DIR, MalformedAnswer, parse_json_object

ROOT = Path(__file__).resolve().parents[2]
BENCH_FILE = ROOT / "data/eval/bench100.jsonl"
BENCH_SEED = 20261202
KINDS = ["phrases", "paragraphes", "pieges"]
PROTOCOLS = ("zero-shot", "few-shot")
N_LOTS = 10

_JSON_ONLY = "Tu réponds uniquement par le texte réécrit, sans commentaire ni guillemets ajoutés."
_RULES = (PROMPTS_DIR / "system.txt").read_text(encoding="utf-8").strip()
assert " " + _JSON_ONLY in _RULES
RULES = _RULES.replace(" " + _JSON_ONLY, "")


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


def lots(items: list[dict]) -> list[list[dict]]:
    """Text i goes in lot i % N_LOTS, so every lot mixes kinds (items are sorted by kind)."""
    return [items[i::N_LOTS] for i in range(N_LOTS)]


def lot_message(protocol: str, texts: dict[str, str]) -> str:
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}")
    shots = ""
    if protocol == "few-shot":
        rows = load_jsonl(PROMPTS_DIR / "fewshot.jsonl")
        shots = "Exemples :\n" + "\n".join(f"- {s['source']}\n  → {s['target']}" for s in rows) + "\n\n"
    return (f"{RULES}\n\n{shots}"
            'Tu reçois un objet JSON {"1": texte, "2": texte, ...}. Réponds UNIQUEMENT par un objet JSON avec les mêmes '
            "clés, chaque valeur étant la réécriture du texte correspondant. Aucun autre texte.\n\n"
            + json.dumps(texts, ensure_ascii=False, indent=1))


def write_kit(items: list[dict], kit_dir: Path) -> None:
    for protocol in PROTOCOLS:
        (kit_dir / protocol).mkdir(parents=True, exist_ok=True)
        for n, lot in enumerate(lots(items), 1):
            texts = {str(k): r["text"] for k, r in enumerate(lot, 1)}
            (kit_dir / protocol / f"lot_{n:02d}.txt").write_text(lot_message(protocol, texts) + "\n", encoding="utf-8")


def parse_protocol(reply_dir: Path, items: list[dict]) -> tuple[dict[str, str], dict[int, list[str]]]:
    """(id -> output found, lot number -> missing keys). Per key, the first valid reply (files sorted by name) wins."""
    outputs: dict[str, str] = {}
    missing: dict[int, list[str]] = {}
    for n, lot in enumerate(lots(items), 1):
        keys = [str(k) for k in range(1, len(lot) + 1)]
        found: dict[str, str] = {}
        for f in sorted(reply_dir.glob(f"lot_{n:02d}*.txt")):
            try:
                answers = parse_json_object(f.read_text(encoding="utf-8"), keys)
            except MalformedAnswer:
                print(f"warning: {f}: no JSON object, ignored", file=sys.stderr)
                continue
            for k, v in answers.items():
                found.setdefault(k, v)
        outputs |= {lot[int(k) - 1]["id"]: v for k, v in found.items()}
        if gone := [k for k in keys if k not in found]:
            missing[n] = gone
    return outputs, missing
