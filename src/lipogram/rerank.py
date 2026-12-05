"""Best-of-n: keep lipogram, non-degenerate candidates and pick the best composite score."""

import math

from lipogram.metrics import degenerate_reason, fluency, len_ratio, oov_rate, sem_sim
from lipogram.rules import is_lipogram

DEFAULT_WEIGHTS = {"sem_sim": 0.5, "fluency": 0.3, "length": 0.2}


def length_score(ratio: float, lo: float = 0.7, hi: float = 1.3) -> float:
    """1 inside [lo, hi], linear decay to 0 at 0.5 outside."""
    return max(0.0, 1.0 - max(lo - ratio, ratio - hi, 0.0) / 0.5)


def composite(c: dict, weights: dict = DEFAULT_WEIGHTS) -> float:
    # exp(mean log-prob) = geometric-mean token probability, already in [0, 1]
    flu = math.exp(c["fluency"]) if c["fluency"] == c["fluency"] else 0.0
    return weights["sem_sim"] * c["sem_sim"] + weights["fluency"] * flu + weights["length"] * length_score(c["len_ratio"])


def best_of_n(candidates: list[dict], weights: dict = DEFAULT_WEIGHTS, strict: bool = True) -> dict:
    """candidates: dicts with output, sem_sim, fluency, len_ratio, degenerate. Never empty-handed: falls back
    to degenerate (or, if not strict, non-lipogram) candidates when nothing better exists.
    strict=True (masked generation): a forbidden char means the mask is broken, so raise."""
    lipo = [c for c in candidates if is_lipogram(c["output"])]
    if strict and len(lipo) < len(candidates):
        bad = next(c["output"] for c in candidates if c not in lipo)
        raise AssertionError(f"masked generation produced a forbidden char: {bad!r}")
    pool = lipo or candidates
    pool = [c for c in pool if c["degenerate"] is None] or pool
    return max(pool, key=lambda c: composite(c, weights))


def candidate_rows(item: dict, cands: list[dict], model, tok, embedder, floor: float | None = None) -> list[dict]:
    """Score generate()'s candidates for best_of_n. fluency is under the generating model; floor recentres sem_sim
    for an embedder other than the calibrated e5 (None = configs/sem_sim_calib.json)."""
    outs = [c["text"] for c in cands]
    sims = sem_sim([item["text"]] * len(outs), outs, embedder, floor)
    flus = fluency(outs, model, tok, batch_size=4)  # full-vocab float32 log_softmax: 16 x 128k+ tokens won't fit next to a bf16 8B
    return [{"id": item["id"], "kind": item.get("kind", ""), "source": item["text"], "output": c["text"],
             "sem_sim": s, "fluency": f, "len_ratio": len_ratio(item["text"], c["text"]),
             "oov_rate": oov_rate(c["text"], item["text"]),
             "degenerate": degenerate_reason(item["text"], c["text"], c["truncated"])}
            for c, s, f in zip(cands, sims, flus)]
