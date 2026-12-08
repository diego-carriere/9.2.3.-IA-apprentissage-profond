"""Scanned book (PDF) -> clean paragraphs: page OCR (pdftoppm + tesseract CLI) and text cleanup."""

import hashlib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from lipogram.gutenberg import WORD
from lipogram.metrics import unknown_words
from lipogram.rules import is_lipogram

SPLIT_WORD = re.compile(r"(\w)-[ \t]*\n[ \t]*(\w)")
FINAL_PUNCT = ".!?…»"


def join_hyphens(text: str) -> str:
    """Glue words cut at a line end (« racon-\\ntait »); keep the hyphen of compounds (« vingt-\\ncinq »)."""
    def join(m: re.Match) -> str:
        i = m.end()
        tail = re.findall(r"^\w*", text[i:])[0]             # rest of the second half, to test the whole word
        head = re.findall(r"\w*$", text[:m.start() + 1])[0]
        glued = head + m.group(2) + tail
        return m.group(1) + (m.group(2) if not unknown_words(glued) else "-" + m.group(2))
    return SPLIT_WORD.sub(join, text)


# Misreads a lexicon cannot see (it skips capitalised words): a stray period inside a word or before a lowercase
# word, a hyphen stuck to a token edge, a lowercase letter followed by a capital inside a word (« Mc… » aside),
# dot leaders, three whole-caps tokens in a row (garbled italics, tables). Hyphens inside words and dashes are fine.
OCR_NOISE = re.compile(
    r"\w\.\w|[.!?…] [a-zà-ÿ]|(?<!\S)-|-(?!\S)|\b(?!Mc|Mac)\w*[a-zà-ÿ][A-ZÀ-Ý]\w*\b|[.…]{4,}"
    r"|(?:(?<!\S)[A-ZÀ-Ý]+[^\w\s]?(?!\S)\s+){2}(?<!\S)[A-ZÀ-Ý]+[^\w\s]?(?!\S)")


def ocr_noise(sentence: str) -> bool:
    return bool(OCR_NOISE.search(sentence))


def words_with_e(text: str) -> list[str]:
    return [w for w in WORD.findall(text) if not is_lipogram(w)]


STRAY = r"[|_\\`~^*°·‘]"          # scan-edge noise tesseract reads as characters
LINE_EDGE_JUNK = re.compile(rf"^\s*(?:\d+|{STRAY}+)\s+|\s+(?:\d+|{STRAY}+)\s*$")  # margin numbers and noise at a line end/start


def clean_line(line: str) -> str:
    line = line.replace("‘—", "—")
    for _ in range(2):
        line = LINE_EDGE_JUNK.sub("", line)
    return re.sub(rf"(?<!\S){STRAY}+(?!\S)", "", line).strip()


def page_paragraphs(page: str) -> list[str]:
    lines = [clean_line(ln) for ln in page.replace("\r", "").split("\n") if not re.fullmatch(r"\s*\d+\s*", ln)]
    blocks = re.split(r"\n\s*\n", join_hyphens("\n".join(lines)))
    return [p for p in (re.sub(r"\bII\b", "Il", re.sub(r"\s+", " ", b)).strip() for b in blocks) if p]  # « Il » read as « II »


def book_paragraphs(pages: list[str]) -> list[str]:
    """Reading-order paragraphs. Tesseract also breaks paragraphs inside sentences and pages cut them: any paragraph
    without final punctuation is merged with the next one."""
    out: list[str] = []
    for para in (p for page in pages for p in page_paragraphs(page)):
        if out and out[-1][-1] not in FINAL_PUNCT:
            out[-1] = f"{out[-1]} {para}"
        else:
            out.append(para)
    return out


def split_spread(img: Image.Image, margin: float = 0.03, gutter: float = 0.02) -> tuple[Image.Image, Image.Image]:
    """Left and right book pages of a two-page scan, trimming the noisy outer edges and the binding."""
    w, h = img.size
    m, g, mh = int(w * margin), int(w * gutter), int(h * margin)
    return img.crop((m, mh, w // 2 - g, h - mh)), img.crop((w // 2 + g, mh, w - m, h - mh))


def _run(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} failed: {r.stderr[:300]}")
    return r.stdout


def ocr_pdf(pdf: Path, cache_dir: Path, first: int = 1, last: int | None = None, lang: str = "fra", dpi: int = 300,
            psm: int = 4, blacklist: str = "", tessdata_dir: Path | None = None) -> list[str]:
    """One raw tesseract text per book page (left then right of each PDF page). `blacklist` = letters tesseract may not
    output (the book has no « e »: forbidding it turns misreads into the next best letter). Cached per page in a
    sub-directory of cache_dir named after every setting and the PDF itself, so a change never reuses stale text."""
    for tool, pkgs in (("tesseract", "tesseract-ocr tesseract-ocr-fra"), ("pdftoppm", "poppler-utils")):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} not found: sudo apt install {pkgs}")
    if last is None:
        last = int(re.search(r"Pages:\s+(\d+)", _run(["pdfinfo", str(pdf)])).group(1))
    size = pdf.stat().st_size if pdf.exists() else 0                                   # another scan never reuses this cache
    tag = hashlib.sha256(repr((lang, dpi, psm, blacklist, str(tessdata_dir), str(pdf.resolve()), size)).encode()).hexdigest()[:8]
    cache_dir = cache_dir / tag
    cache_dir.mkdir(parents=True, exist_ok=True)
    tess = ["--tessdata-dir", str(tessdata_dir)] if tessdata_dir else []
    tess += ["-c", f"tessedit_char_blacklist={blacklist}"] if blacklist else []
    texts = []
    for p in range(first, last + 1):
        files = [cache_dir / f"p{p:03d}_{side}.txt" for side in "LR"]
        if not all(f.exists() for f in files):
            with tempfile.TemporaryDirectory() as tmp:
                _run(["pdftoppm", "-f", str(p), "-l", str(p), "-r", str(dpi), "-gray", "-png", str(pdf), f"{tmp}/pg"])
                for img_file, f in zip(split_spread(Image.open(next(Path(tmp).glob("pg-*.png")))), files):
                    png = Path(tmp) / f"{f.stem}.png"
                    img_file.save(png)
                    f.write_text(_run(["tesseract", str(png), "stdout", "-l", lang, "--psm", str(psm), *tess]), encoding="utf-8")
        texts += [f.read_text(encoding="utf-8") for f in files]
    return texts
