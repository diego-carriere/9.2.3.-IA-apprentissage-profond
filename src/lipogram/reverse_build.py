"""Reverse direction: a human-written lipogram (OCR'd book) is the target, the teacher writes the plain-French source.

Everything this module produces stays local (data/processed/*, git-ignored): the book is still under copyright.
"""

import hashlib
import json
import random
import re
import sys
from collections import abc
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from lipogram.data_build import BudgetExceeded, Teacher, TeacherError, ask_json, normalize
from lipogram.gutenberg import SENT_SPLIT, WORD
from lipogram.rules import is_lipogram

DOMAIN = "lipogramme_humain"
ORIGIN = "human_lipogram"
FINAL_PUNCT = ".!?…»"
CLEAN_CHARS = re.compile(r"[A-Za-zÀ-ÿŒœ\s.,;:!?…«»'’()\-—–\"“”]+")  # no digit or symbol: OCR garbage like « 1ROQ1jICAl1OH »


def _words(text: str) -> int:
    return len(WORD.findall(text))


def _pack(paragraph: str, max_words: int) -> list[str]:
    """A paragraph over max_words becomes consecutive sentence groups of at most max_words (a lone longer sentence is lost)."""
    if _words(paragraph) <= max_words:
        return [paragraph]
    chunks, cur = [], ""
    for sentence in SENT_SPLIT.split(paragraph):
        if _words(sentence) > max_words:
            chunks, cur = chunks + ([cur] if cur else []), ""
        elif cur and _words(cur) + _words(sentence) > max_words:
            chunks, cur = chunks + [cur], sentence
        else:
            cur = f"{cur} {sentence}".strip()
    return chunks + ([cur] if cur else [])


def _well_formed(t: str) -> bool:
    return (bool(CLEAN_CHARS.fullmatch(t)) and (t[0].isupper() or t[0] in "«—–") and t[-1] in FINAL_PUNCT
            and t.count("«") == t.count("»") and is_lipogram(t))  # no looks_french: its function words all hold an « e »


def clean_runs(paragraphs: list[str], ok: Callable[[str], bool]) -> list[str]:
    """Each paragraph cut into runs of consecutive sentences that all satisfy `ok`: a misread sentence costs itself,
    not the paragraph. A run never spans a rejected sentence."""
    runs = []
    for paragraph in paragraphs:
        run: list[str] = []
        for sentence in SENT_SPLIT.split(paragraph):
            if ok(sentence):
                run.append(sentence)
            elif run:
                runs.append(" ".join(run))
                run = []
        if run:
            runs.append(" ".join(run))
    return runs


def cut_passages(paragraphs: list[str], min_words: int, max_words: int) -> list[str]:
    """Passages of min_words..max_words in book order: short pieces merge forward, a trailing short remainder is dropped."""
    passages, acc = [], ""
    for piece in (c for p in paragraphs for c in _pack(p, max_words)):
        acc = f"{acc} {piece}".strip()
        if _words(acc) >= min_words:
            if _words(acc) <= max_words:
                passages.append(acc)
            acc = ""
    seen, out = set(), []
    for t in passages:
        if _well_formed(t) and normalize(t) not in seen:
            seen.add(normalize(t))
            out.append(t)
    return out


def split_blocks(n_blocks: int, seed: int) -> list[str]:
    """90/5/5 over blocks: in a seeded shuffle, positions 18 and 19 of every 20 are val and test."""
    order = list(range(n_blocks))
    random.Random(seed).shuffle(order)
    splits = ["train"] * n_blocks
    for pos, block in enumerate(order):
        splits[block] = {18: "val", 19: "test"}.get(pos % 20, "train")
    return splits


def make_sources(texts: list[str], block_size: int, seed: int, attribution: str) -> list[dict]:
    """sources.jsonl rows; consecutive passages share a split so neighbours never straddle train and test."""
    splits = split_blocks(-(-len(texts) // block_size), seed)
    return [{"text": t, "domain": DOMAIN, "attribution": attribution,
             "id": hashlib.sha256(normalize(t).encode()).hexdigest()[:12], "split": splits[i // block_size]}
            for i, t in enumerate(texts)]


def reverse_system() -> str:
    """Teacher prompt for the easy direction: plain French, no letter constraint (the lipogram is the book's text)."""
    return ("Tu reçois des extraits d'un roman écrit sans la lettre « e ». Tu réécris chacun en français courant et "
            "naturel, avec tous les mots que tu veux, y compris ceux qui contiennent la lettre « e ». "
            "Tu gardes exactement le sens, les noms propres tels quels et le registre. Longueur : entre 90 % et 120 % "
            "de l'extrait, en caractères. Tu ne résumes pas, tu n'ajoutes aucune information, tu ne commentes pas. "
            'Tu reçois un objet JSON {"1": texte, "2": texte, ...}. Réponds UNIQUEMENT par un objet JSON avec les mêmes '
            "clés, chaque valeur étant la réécriture du texte correspondant. Aucun autre texte.")


def rewrite_normal(teacher: Teacher, texts: list[str], system: str | None = None) -> list[str | None]:
    """Plain-French rewrite of each text, or None if missing, a copy of the passage, or itself without any « e »."""
    system = system or reverse_system()
    keys = [str(i + 1) for i in range(len(texts))]
    got = ask_json(teacher, system, json.dumps(dict(zip(keys, texts)), ensure_ascii=False), keys)
    return [got[k] if k in got and normalize(got[k]) != normalize(t) and not is_lipogram(got[k]) else None
            for k, t in zip(keys, texts)]


def reverse_rows(sources: list[dict], rewrites: list[str | None]) -> list[dict]:
    """Journal rows (same schema as rewrites.jsonl): source = the teacher's plain French, target = the book's passage."""
    return [{"id": s["id"], "domain": s["domain"], "split": s["split"], "attribution": s["attribution"],
             "source": r, "target": s["text"], "repairs": 0, "origin": ORIGIN}
            for s, r in zip(sources, rewrites) if r is not None]


def iter_pairs(sources: list[dict], done_ids: set[str], teacher: Teacher, batch_size: int, workers: int = 1,
               limit: int | None = None) -> abc.Iterator[list[dict]]:
    """Journal rows batch by batch, in order, for the first `limit` sources not in done_ids. A teacher error or the call
    budget ends the run after the batches already yielded; rows left out are retried by the next run."""
    todo = [s for s in sources if s["id"] not in done_ids][:limit]
    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
    system = reverse_system()
    with ThreadPoolExecutor(workers) as pool:
        for w in range(0, len(batches), workers):
            window = batches[w:w + workers]
            futures = [pool.submit(rewrite_normal, teacher, [s["text"] for s in b], system) for b in window]
            for b, fut in zip(window, futures):
                try:
                    outs = fut.result()
                except (BudgetExceeded, TeacherError) as e:
                    print(f"stopped: {e}", file=sys.stderr)
                    return
                yield reverse_rows(b, outs)
