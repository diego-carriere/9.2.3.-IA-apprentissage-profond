"""Calibrate sem_sim: python scripts/calibrate_sem_sim.py [--export-human] [--human outputs/calibration/human_rating.csv] [--embedder NAME]

Default: floor = mean raw cosine of unrelated pairs (same domain, similar length) -> configs/sem_sim_calib.json,
then a report: teacher pairs vs synthetic negatives (AUC).
--export-human: 60 pairs to rate blind (fidelite 1-5).  --human: Spearman and a min_sem_sim suggestion from those ratings.
"""

import argparse
import csv
import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lipogram.metrics import CALIB, EMBEDDER, export_human_csv, load_embedder, sem_sim, sem_sim_raw  # noqa: E402

N_FLOOR = 2000
OUT = ROOT / "outputs" / "calibration"


def unrelated_pairs(sources: list[dict], n: int, rnd: random.Random) -> list[tuple[str, str]]:
    """Source <-> another source of the same domain whose length is within 20 %: the confusable case."""
    by_domain = defaultdict(list)
    for s in sources:
        by_domain[s["domain"]].append(s["text"])
    pairs = []
    for s in rnd.sample(sources, n):
        close = [t for t in by_domain[s["domain"]] if t != s["text"] and 0.8 <= len(t) / len(s["text"]) <= 1.2]
        if close:
            pairs.append((s["text"], rnd.choice(close)))
    return pairs


def corrupt(text: str, rnd: random.Random) -> dict[str, str]:
    words = text.split()
    return {"shuffled": " ".join(rnd.sample(words, len(words))),
            "truncated": " ".join(w[:max(2, len(w) // 2)] if len(w) > 4 else w for w in words)}


def teacher_pairs() -> list[tuple[str, str]]:
    rows = [json.loads(line) for split in ("train", "val", "test") for line in
            (ROOT / f"data/processed/sft/{split}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return [(r["source"], r["target"]) for r in rows]


def unrelated_raw(embedder, rnd: random.Random) -> tuple[list[tuple[str, str]], list[float]]:
    """N_FLOOR unrelated pairs (same domain, similar length) and their raw cosines."""
    sources = [json.loads(line) for line in (ROOT / "data/processed/sources.jsonl").read_text(encoding="utf-8").splitlines()]
    un = unrelated_pairs(sources, N_FLOOR, rnd)
    return un, sem_sim_raw([a for a, _ in un], [b for _, b in un], embedder)


def floor_only(name: str) -> None:
    """Floor of another embedder (e.g. the best-of-n selection one): printed, configs/sem_sim_calib.json untouched."""
    _, raw = unrelated_raw(load_embedder(name, "cpu"), random.Random(0))
    print(f"{name}: floor = {st.fmean(raw):.4f} (n={len(raw)}, sd={st.pstdev(raw):.4f}) -- not written to {CALIB.name}")


def calibrate(embedder) -> None:
    rnd = random.Random(0)
    un, raw = unrelated_raw(embedder, rnd)
    floor = st.fmean(raw)
    CALIB.write_text(json.dumps({"embedder": EMBEDDER, "floor": round(floor, 4), "n": len(raw), "seed": 0,
                                 "unrelated_sd": round(st.pstdev(raw), 4)}, indent=2) + "\n", encoding="utf-8")
    print(f"floor = {floor:.4f} (n={len(raw)}, sd={st.pstdev(raw):.4f}) -> {CALIB.relative_to(ROOT)}")

    S, T = map(list, zip(*teacher_pairs()))
    pos = sem_sim(S, T, embedder, floor)
    negs = {"unrelated": sem_sim([a for a, _ in un[:len(S)]], [b for _, b in un[:len(S)]], embedder, floor)}
    for kind in ("shuffled", "truncated"):
        negs[kind] = sem_sim(S, [corrupt(t, rnd)[kind] for t in T], embedder, floor)
    fmt = lambda x: f"mean {st.fmean(x):.3f}  sd {st.pstdev(x):.3f}  min {min(x):.3f}  max {max(x):.3f}"
    print(f"\n{'teacher pairs':12s} (n={len(pos)})  {fmt(pos)}")
    for kind, x in negs.items():
        auc = roc_auc_score([1] * len(pos) + [0] * len(x), pos + x)
        print(f"{kind:12s} AUC vs teacher {auc:.2f}  {fmt(x)}")


def export_human() -> None:
    """30 teacher pairs + 15 unrelated + 15 corrupted, shuffled and unlabelled by export_human_csv."""
    rnd = random.Random(1)
    sources = [json.loads(line) for line in (ROOT / "data/processed/sources.jsonl").read_text(encoding="utf-8").splitlines()]
    pairs = rnd.sample(teacher_pairs(), 30) + unrelated_pairs(sources, 15, rnd)
    pairs += [(s, corrupt(t, rnd)[rnd.choice(["shuffled", "truncated"])]) for s, t in rnd.sample(teacher_pairs(), 15)]
    rows = [{"id": f"cal-{i:02d}", "source": s, "output": o} for i, (s, o) in enumerate(pairs)]
    OUT.mkdir(parents=True, exist_ok=True)
    export_human_csv(rows, OUT / "human_rating.csv", k=len(rows), seed=0)
    print(f"{len(rows)} pairs -> {OUT / 'human_rating.csv'} (rate the fidelite_1_5 column)")


def analyse_human(path: Path, embedder) -> None:
    rows = [r for r in csv.DictReader(path.open(encoding="utf-8")) if r["fidelite_1_5"].strip()]
    sims = sem_sim([r["source"] for r in rows], [r["sortie"] for r in rows], embedder)
    ratings = [int(r["fidelite_1_5"]) for r in rows]
    print(f"n={len(rows)}  Spearman(sem_sim, fidelite) = {spearmanr(sims, ratings).statistic:.2f}  (>= 0.5 to keep e5)")
    for t in sorted(set(round(s, 2) for s in sims)):
        low, high = [r for s, r in zip(sims, ratings) if s < t], [r for s, r in zip(sims, ratings) if s >= t]
        if low and high and max(low) <= 2 and min(high) >= 3:
            print(f"threshold {t:.2f} separates fidelite <= 2 from >= 3")
            return
    print("no threshold separates fidelite <= 2 from >= 3 cleanly: pick one by hand from the table")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-human", action="store_true")
    ap.add_argument("--human", type=Path)
    ap.add_argument("--embedder", help="only print the floor of this other embedder (best-of-n selection)")
    args = ap.parse_args()
    if args.embedder and args.embedder != EMBEDDER:
        return floor_only(args.embedder)
    embedder = load_embedder(EMBEDDER, "cpu")
    if args.export_human:
        export_human()
    elif args.human:
        analyse_human(args.human, embedder)
    else:
        calibrate(embedder)


if __name__ == "__main__":
    main()
