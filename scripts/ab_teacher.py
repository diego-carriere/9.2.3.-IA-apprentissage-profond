"""A/B of the teacher's first-pass closing instruction (first-pass thinking ≈ 81 % of the teacher's cost):
« vérifie chaque mot lettre par lettre » (VERIFY) vs « un correcteur automatique vérifie après toi » (NO_VERIFY).

python scripts/ab_teacher.py --n 50

Runs on the next n sources not yet in the journal, batched like `build_data.py pairs` would batch them: the adopted
arm's answers stay in the teacher cache, so the next `pairs` run reuses them for free. Nothing is written to the journal.
Adopt NO_VERIFY if thinking tokens per kept pair drop by >= 20 % and retention drops by <= 2 points.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from build_data import SOURCES, len_bounds, load_journal, make_teacher  # also puts src/ on sys.path
from lipogram.data_build import rejection_reason, rewrite_batch, teacher_system
from lipogram.metrics import load_embedder, sem_sim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    t, f = cfg["teacher"], cfg["filter"]
    journal = load_journal()
    sources = [s["text"] for s in map(json.loads, SOURCES.open(encoding="utf-8")) if s["id"] not in journal][:args.n]
    batches = [sources[i:i + t["batch_size"]] for i in range(0, len(sources), t["batch_size"])]
    embedder = load_embedder()
    for name, verify in (("VERIFY", True), ("NO_VERIFY", False)):
        teacher, system = make_teacher(t), teacher_system(verify)
        with ThreadPoolExecutor(t.get("workers", 1)) as pool:
            outs = [o for b in pool.map(lambda b: rewrite_batch(teacher, b, t["max_repairs"], len_bounds(f), system), batches)
                    for o in b]
        sims = sem_sim([o["source"] for o in outs], [o["target"] for o in outs], embedder)
        kept = sum(rejection_reason(o["source"], o["target"], s, f) is None for o, s in zip(outs, sims))
        print(json.dumps({"arm": name, "sources": len(outs), "first_try": sum(o["repairs"] == 0 for o in outs),
                          "repairs": sum(o["repairs"] for o in outs), "kept": kept, "retention": round(kept / len(outs), 3),
                          "thinking_tokens": teacher.thinking, "thinking_per_kept": round(teacher.thinking / max(kept, 1)),
                          "new_calls": teacher.calls, "indicative_cost_usd": round(teacher.indicative_cost, 3)}))


if __name__ == "__main__":
    main()
