"""Frozen 100-text benchmark subset of the eval set (stratified: 60 phrases, 25 paragraphes, 15 pieges)."""

import json
import random
import re
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

from lipogram.data_build import PROMPTS_DIR, MalformedAnswer, parse_json_object
from lipogram.metrics import degenerate_reason, len_ratio, oov_rate, score_rows
from lipogram.rules import has_forbidden, is_lipogram, strip_forbidden

ROOT = Path(__file__).resolve().parents[2]
BENCH_FILE = ROOT / "data/eval/bench100.jsonl"
BENCH_SEED = 20261202
KINDS = ["phrases", "paragraphes", "pieges"]
PROTOCOLS = ("zero-shot", "few-shot")
N_LOTS = 10
CLAUDE_SYSTEM = "Tu es un assistant."

_JSON_ONLY = "Tu réponds uniquement par le texte réécrit, sans commentaire ni guillemets ajoutés."
_RULES = (PROMPTS_DIR / "system.txt").read_text(encoding="utf-8").strip()
assert " " + _JSON_ONLY in _RULES
RULES = _RULES.replace(" " + _JSON_ONLY, "")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]  # not splitlines: U+2028 etc. may sit raw in a line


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


def baseline_outputs(items: list[dict]) -> dict[str, dict[str, str]]:
    """Reference rows scored like any model: the source itself, and the source with its forbidden chars deleted."""
    return {"original__copie": {it["id"]: it["text"] for it in items},
            "e-delete__suppression": {it["id"]: strip_forbidden(it["text"]) for it in items}}


def forbidden_word_share(items: list[dict]) -> float:
    words = [w for it in items for w in re.findall(r"[^\W\d_]+", it["text"])]
    return sum(map(has_forbidden, words)) / len(words)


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


def lot_texts(lot: list[dict]) -> dict[str, str]:
    return {str(k): r["text"] for k, r in enumerate(lot, 1)}


def write_kit(items: list[dict], kit_dir: Path) -> None:
    for protocol in PROTOCOLS:
        (kit_dir / protocol).mkdir(parents=True, exist_ok=True)
        for n, lot in enumerate(lots(items), 1):
            (kit_dir / protocol / f"lot_{n:02d}.txt").write_text(lot_message(protocol, lot_texts(lot)) + "\n", encoding="utf-8")


def run_claude(items: list[dict], protocol: str, reply_dir: Path, runner: Callable, lot_numbers: list[int] | None = None,
               model: str = "opus", effort: str = "high") -> int:
    """One call per lot, reply saved as lot_XX.txt (an existing file is a cache hit). Returns the number of new calls."""
    reply_dir.mkdir(parents=True, exist_ok=True)
    calls = 0
    for n, lot in enumerate(lots(items), 1):
        path = reply_dir / f"lot_{n:02d}.txt"
        if (lot_numbers and n not in lot_numbers) or path.exists():
            continue
        out = runner(CLAUDE_SYSTEM, lot_message(protocol, lot_texts(lot)), model, effort)  # TeacherError propagates: lot stays to do
        path.write_text(out["result"], encoding="utf-8")
        entry = {"lot": n, "protocol": protocol, "model": model, "effort": effort}
        entry |= {k: out[k] for k in ("total_cost_usd", "duration_ms", "usage", "modelUsage") if k in out}
        with (reply_dir / "calls.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        calls += 1
    return calls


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


def run_gen(items: list[dict], out_path: Path, gen_one: Callable[[int, dict], dict], limit: int | None = None) -> list[float]:
    """Append {id, output, truncated} per text (flushed), skipping ids already written. Returns seconds per new text."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    keep, done = [], set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").split("\n"):  # not splitlines: U+2028 etc. may sit raw in a line
            try:
                done.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue  # drop invalid lines (e.g. a partial one after a crash), keep every valid one
            keep.append(line)
    out_path.write_text("".join(line + "\n" for line in keep), encoding="utf-8")
    seconds = []
    with out_path.open("a", encoding="utf-8") as f:
        for i, item in enumerate(items[:limit]):
            if item["id"] in done:
                continue
            t0 = time.perf_counter()
            res = gen_one(i, item)  # position i (not a counter) keeps the seed stable across resumes
            seconds.append(time.perf_counter() - t0)
            f.write(json.dumps({"id": item["id"], "output": res["text"], "truncated": res["truncated"]}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(items[:limit])}] {seconds[-1]:.1f}s  {res['text'][:80]!r}", flush=True)
    return seconds


def score_items(items: list[dict], outputs: dict[str, dict], sim_fn: Callable[[list[str], list[str]], list[float]],
                flu_fn: Callable[[list[str]], list[float]], gm_fn: Callable[[list[str]], list[float]] | None = None) -> list[dict]:
    """One row per item; a missing or blank output is a failure (is_lipogram("") is True, so it is forced to False)."""
    if unknown := set(outputs) - {it["id"] for it in items}:
        raise ValueError(f"ids not in the benchmark: {sorted(unknown)[:5]}")
    nan = float("nan")
    rows = [{"id": it["id"], "kind": it["kind"], "source": it["text"], "output": "", "lipogram": False, "sem_sim": 0.0,
             "fluency": nan, "oov_rate": nan, "gm_100w": nan, "len_ratio": 0.0,
             "degenerate": "empty" if it["id"] in outputs else "missing"} for it in items]
    live = [(r, outputs[r["id"]]) for r in rows if outputs.get(r["id"], {}).get("output", "").strip()]
    if live:
        texts = [o["output"] for _, o in live]
        sims, flus = sim_fn([r["source"] for r, _ in live], texts), flu_fn(texts)
        gms = gm_fn(texts) if gm_fn else [nan] * len(texts)
        for (r, o), sim, flu, gm in zip(live, sims, flus, gms):
            r |= {"output": o["output"], "lipogram": is_lipogram(o["output"]), "sem_sim": sim, "fluency": flu, "gm_100w": gm,
                  "oov_rate": oov_rate(o["output"], r["source"]), "len_ratio": len_ratio(r["source"], o["output"]),
                  "degenerate": degenerate_reason(r["source"], o["output"], o.get("truncated", False))}
    return rows


def bootstrap_ci(values: list[float], n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95 % percentile bootstrap interval of the mean (nan, nan if empty)."""
    if not values:
        return float("nan"), float("nan")
    rnd = random.Random(seed)
    means = sorted(statistics.fmean(rnd.choices(values, k=len(values))) for _ in range(n))
    return means[int(0.025 * (n - 1))], means[int(0.975 * (n - 1))]


def aggregate(rows: list[dict], min_sem_sim: float) -> dict:
    ok = [float(r["lipogram"] and r["degenerate"] is None and r["sem_sim"] >= min_sem_sim) for r in rows]
    return score_rows(rows) | {"lipogram_rate": statistics.fmean(r["lipogram"] for r in rows), "success_rate": statistics.fmean(ok),
                               "success_rate_ci": list(bootstrap_ci(ok)),
                               "sem_sim_mean_ci": list(bootstrap_ci([r["sem_sim"] for r in rows]))}


_OVERALL = ["success_rate", "lipogram_rate", "sem_sim_mean", "fluency_mean", "oov_rate_mean", "gm_100w_mean", "len_in_range",
            "degenerate_rate"]
_BY_KIND = ["lipogram_rate", "sem_sim_mean"]
_COST = ["% vocab interdit", "s/texte", "VRAM max (Go)"]


def _fmt(v) -> str:
    return "—" if v is None or v != v else f"{v:.3f}"


def _cell(agg: dict, k: str) -> str:
    """Value, with its bootstrap interval when the scores have one (older score files have none)."""
    ci = agg.get(f"{k}_ci")
    return _fmt(agg.get(k)) if ci is None or agg.get(k) is None else f"{agg[k]:.3f} [{ci[0]:.3f}–{ci[1]:.3f}]"


def _table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join(f"| {' | '.join(r)} |" for r in [header, ["---"] * len(header), *rows])


def render_table(scores: dict[str, dict], metas: dict[str, dict], appendix: str = "") -> str:
    names = sorted(scores)
    label = lambda n: n.replace("__", " / ")  # noqa: E731
    refs = ", ".join(sorted({s["ref"] for s in scores.values()}))
    t1 = _table(["modèle / variante", *_OVERALL], [[label(n), *(_cell(scores[n]["overall"], k) for k in _OVERALL)] for n in names])
    t2 = _table(["modèle / variante", *(f"{k} {m}" for k in KINDS for m in _BY_KIND)],
                [[label(n), *(_fmt(scores[n]["by_kind"][k].get(m)) for k in KINDS for m in _BY_KIND)] for n in names])
    t3 = _table(["modèle / variante", *_COST], [[label(n), _fmt(None if (f := metas[n].get("mask_forbidden_frac")) is None else 100 * f),
                                                 _fmt(metas[n].get("sec_per_text")), _fmt(metas[n].get("peak_vram_gb"))]
                                                for n in sorted(metas)])
    return f"Référence fluency : {refs}\n\n{t1}\n\n{t2}\n\n{t3}\n\n{appendix}\n"
