"""Reverse direction (sans « e » -> avec « e »): an OCR'd lipogram book gives the targets, the teacher the plain-French sources.

python scripts/build_reverse.py ocr --pdf BOOK.pdf --attribution "Auteur, Titre (année)"   # -> data/processed/reverse_sources.jsonl
python scripts/build_reverse.py pairs --limit 50          # teacher rewrites -> data/processed/rewrites_reverse.jsonl
python scripts/build_data.py pairs --limit 0               # then refilter everything into sft/

Every file written here is git-ignored: the book is still under copyright. `pairs` is resumable (ids already in the journal are skipped).
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from build_data import PROCESSED, journal_file, load_journal, make_teacher  # noqa: E402
from lipogram.data_build import Teacher  # noqa: E402
from lipogram.gutenberg import SENT_SPLIT, WORD  # noqa: E402
from lipogram.metrics import unknown_words  # noqa: E402
from lipogram.ocr_book import book_paragraphs, ocr_noise, ocr_pdf, words_with_e  # noqa: E402
from lipogram.reverse_build import ORIGIN, clean_runs, cut_passages, iter_pairs, make_sources  # noqa: E402
from lipogram.rules import FORBIDDEN_CHARS  # noqa: E402

CONFIG = Path("configs/data.yaml")
SOURCES = PROCESSED / "reverse_sources.jsonl"


def page_report(pages: list[str], first_page: int, alert: float) -> None:
    """The book has no « e »: the share of words with one is OCR noise. The lexicon share also catches e-free misreads."""
    oov = []
    for i, text in enumerate(pages):
        n = len(WORD.findall(text))
        if not n:
            continue
        e_rate, oov_rate = len(words_with_e(text)) / n, len(unknown_words(text)) / n
        oov.append(oov_rate)
        if e_rate > alert:
            print(f"  alert: scan page {first_page + i // 2}{'LR'[i % 2]}: {e_rate:.1%} words with « e », {oov_rate:.1%} out of lexicon")
    print(f"{len(pages)} book pages, mean out-of-lexicon rate {sum(oov) / len(oov):.1%}" if oov else "no text found")


def cmd_ocr(args: argparse.Namespace, out: Path = SOURCES) -> None:
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["corpus"]
    pages = ocr_pdf(Path(args.pdf), Path(args.cache), args.first_page, args.last_page,
                    blacklist="".join(sorted(FORBIDDEN_CHARS)), tessdata_dir=Path(args.tessdata_dir) if args.tessdata_dir else None)
    page_report(pages, args.first_page, args.page_alert)
    paragraphs = book_paragraphs(pages)
    sentences = sum(len(SENT_SPLIT.split(p)) for p in paragraphs)
    runs = clean_runs(paragraphs, lambda s: not unknown_words(s) and not ocr_noise(s))  # a misread would sit in the target
    dropped = sentences - sum(len(SENT_SPLIT.split(r)) for r in runs)
    items = make_sources(cut_passages(runs, c["min_words"], c["max_words"]), args.block_size, args.seed, args.attribution)
    if out.exists():  # a passage already known keeps its split: dropping one passage must not shift every later block
        known = {r["id"]: r["split"] for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
        for item in items:
            item["split"] = known.get(item["id"], item["split"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
    total = sum(len(WORD.findall(p)) for p in paragraphs)
    kept = sum(len(WORD.findall(r["text"])) for r in items)
    print(f"{dropped} sentences dropped (out-of-lexicon word or OCR noise)")
    print(f"{len(items)} passages ({kept}/{total} words kept = {kept / max(total, 1):.0%}); "
          f"splits {dict(Counter(r['split'] for r in items))}")


def cmd_pairs(args: argparse.Namespace, teacher: Teacher | None = None, processed: Path = PROCESSED) -> None:
    t = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["teacher"]
    teacher = teacher or make_teacher(t)
    sources = [json.loads(line) for line in (processed / SOURCES.name).read_text(encoding="utf-8").splitlines()]
    journal = load_journal(processed)
    done, added = set(journal), 0
    stale = [i for i, r in journal.items() if r.get("origin") == ORIGIN and i not in {s["id"] for s in sources}]
    if stale:
        print(f"warning: {len(stale)} journal rows without a source in {SOURCES.name} (ocr was re-run?): they stay in sft/")
    with (processed / journal_file("reverse").name).open("a", encoding="utf-8") as jf:
        for rows in iter_pairs(sources, done, teacher, t["batch_size"], t.get("workers", 1), args.limit):
            jf.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            jf.flush()
            added += len(rows)
    print(f"{added} rows added ({teacher.calls} new teacher calls); run `python scripts/build_data.py pairs --limit 0` to rebuild sft/")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    o = sub.add_parser("ocr", help="PDF -> reverse_sources.jsonl")
    o.add_argument("--pdf", required=True)
    o.add_argument("--attribution", required=True, help='credit written in every row, e.g. "Auteur, Titre (année)"')
    o.add_argument("--first-page", type=int, default=1)
    o.add_argument("--last-page", type=int)
    o.add_argument("--cache", default="data/cache/ocr")
    o.add_argument("--tessdata-dir", help="folder holding a more accurate fra.traineddata (tessdata_best) than the system one")
    o.add_argument("--block-size", type=int, default=20)
    o.add_argument("--seed", type=int, default=20261208)
    o.add_argument("--page-alert", type=float, default=0.02, help="flag pages with more than this share of words containing « e »")
    o.set_defaults(func=cmd_ocr)
    p = sub.add_parser("pairs", help="teacher rewrites -> rewrites_reverse.jsonl")
    p.add_argument("--limit", type=int, help="new sources to send to the teacher")
    p.set_defaults(func=cmd_pairs)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
