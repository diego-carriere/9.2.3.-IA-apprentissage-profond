# Sens inverse (sans « e » → avec « e ») Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Transformer un livre-lipogramme scanné (PDF) en paires d'entraînement (réécriture avec « e » → passage sans « e »), 100 % locales, intégrées à `sft/`.

**Architecture:** `ocr_book.py` (PDF → paragraphes, tesseract par `subprocess`) et `reverse_build.py` (paragraphes → passages → réécriture par l'enseignant → lignes de journal) dans `src/lipogram/`, pilotés par `scripts/build_reverse.py`. Les lignes ont le format du journal et vont dans `data/processed/rewrites_reverse.jsonl` (ignoré par git, fusionné par `load_journal`). `build_data.py pairs --limit 0` refiltre ensuite tout vers `sft/`.

**Tech Stack:** Python 3.14 (`../.venv`), Pillow (déjà installé), binaires `pdftoppm` (poppler, présent) et `tesseract` + `tesseract-ocr-fra` (installés par l'utilisateur), pytest.

**Spec:** `docs/superpowers/specs/2026-12-08-sens-inverse-design.md`

## Global Constraints

- Aucun nom de livre ni d'auteur dans un fichier versionné (code, config, tests, noms de fichiers, domaine) : l'attribution est un argument de ligne de commande, jamais une constante.
- Fichiers générés : `data/processed/reverse_sources.jsonl`, `data/processed/rewrites_reverse.jsonl`, cache OCR dans `data/cache/ocr/` ; tous déjà ignorés par `.gitignore` (`data/processed/*`, `data/cache/`).
- Domaine : `lipogramme_humain`. Champ de ligne : `origin: "human_lipogram"`. Lignes de journal : `id, domain, split, attribution, source, target, repairs (=0), origin`.
- `source` = réécriture avec « e » de l'enseignant ; `target` = passage du livre, jamais modifié, jamais réparé.
- Passages de 8 à 120 mots (`corpus.min_words` / `corpus.max_words` de `configs/data.yaml`). Splits 90/5/5 par blocs de 20 passages contigus (18 train / 1 val / 1 test sur 20 blocs).
- Pas de nouvelle dépendance Python. Filtre existant (`rejection_reason`, `configs/data.yaml: filter`) inchangé.
- Commits : pas de trailer `Co-Authored-By` ni mention Claude (règle de `CLAUDE.md`).
- Tests : `../.venv/bin/python -m pytest <chemin> -v` depuis la racine du dépôt.

## Review Focus

- Un paragraphe coupé par un changement de page (la page finit sans ponctuation finale) est recollé (Task 1).
- Un mot composé coupé en fin de ligne (« vingt-\ncinq ») garde son trait d'union ; un mot simple (« racon-\ntait ») est recollé (Task 1).
- Un numéro de page seul sur une ligne n'entre jamais dans un passage (Task 1).
- `tesseract` ou la langue `fra` absents : message d'erreur qui donne la commande d'installation, pas une trace obscure (Task 2).
- Le même PDF relu ne relance pas l'OCR (cache par page) ; un passage identique deux fois n'est gardé qu'une fois (Tasks 2, 3).
- Réponse de l'enseignant incomplète, absente, ou copie du passage : la ligne n'est pas journalisée, donc retentée au prochain `pairs` ; un `TeacherError`/`BudgetExceeded` en cours de route n'écarte pas les lots déjà finis (Task 4).
- Une ligne `human_lipogram` rejetée par le filtre n'est jamais envoyée à `repair` (Task 5).

---

### Task 1: Nettoyage du texte OCR

**Files:**
- Create: `src/lipogram/ocr_book.py`
- Test: `tests/test_ocr_book.py`

**Interfaces:**
- Produces:
  - `join_hyphens(text: str) -> str`
  - `words_with_e(text: str) -> list[str]` : mots (`WORD` de `lipogram.gutenberg`) contenant un caractère interdit (`is_lipogram` faux)
  - `book_paragraphs(pages: list[str]) -> list[str]` : paragraphes en ordre de lecture, espaces normalisés

- [ ] **Step 1: Write the failing tests** in `tests/test_ocr_book.py`

```python
from lipogram.ocr_book import book_paragraphs, join_hyphens, words_with_e


def test_join_hyphens_joins_split_word_but_keeps_compound():
    assert join_hyphens("il racon-\ntait tout") == "il racontait tout"
    assert join_hyphens("vingt-\ncinq cousins") == "vingt-cinq cousins"   # « vingtcinq » is not French
    assert join_hyphens("un tiret - seul\nsuite") == "un tiret - seul\nsuite"


def test_words_with_e_flags_every_forbidden_letter():
    assert words_with_e("Un jour, il imagina Marec, élève, cœur") == ["Marec", "élève", "cœur"]


def test_page_numbers_dropped_and_paragraph_merged_across_page_break():
    pages = ["Le vieux chat noir dormait sur un tapis, tout près du\n\n42",
             "feu, dans un coin chaud de la salle.\n\nIl rêvait de souris."]
    assert book_paragraphs(pages) == ["Le vieux chat noir dormait sur un tapis, tout près du feu, dans un coin chaud de la salle.",
                                      "Il rêvait de souris."]


def test_paragraph_ending_with_final_punctuation_is_not_merged():
    assert book_paragraphs(["Il partit.", "Il revint."]) == ["Il partit.", "Il revint."]
```

- [ ] **Step 2: Run to verify failure**

Run: `../.venv/bin/python -m pytest tests/test_ocr_book.py -v`
Expected: FAIL (`ModuleNotFoundError: lipogram.ocr_book`).

- [ ] **Step 3: Implement in `src/lipogram/ocr_book.py`**
  - `join_hyphens`: regex `(\w)-\n(\w)` ; garder le trait d'union si `unknown_words(a + b)` (de `lipogram.metrics`) n'est pas vide, sinon recoller sans.
  - `book_paragraphs`: pour chaque page, retirer les lignes composées uniquement de chiffres, appliquer `join_hyphens`, couper sur les lignes vides, joindre les lignes d'un bloc par un espace. Si le dernier paragraphe d'une page ne finit pas par un de `.!?…»`, le fusionner avec le premier paragraphe de la page suivante.

- [ ] **Step 4: Run to verify pass**

Run: `../.venv/bin/python -m pytest tests/test_ocr_book.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/lipogram/ocr_book.py tests/test_ocr_book.py
git commit -m "feat(ocr): nettoyage du texte OCR (césures, numéros de page, paragraphes coupés)"
```

---

### Task 2: Pages du PDF → texte (pdftoppm + tesseract)

**Files:**
- Modify: `src/lipogram/ocr_book.py`
- Test: `tests/test_ocr_book.py`

**Interfaces:**
- Consumes: rien de la Task 1.
- Produces:
  - `split_spread(img: PIL.Image.Image) -> tuple[Image, Image]` : moitiés gauche et droite, avec rognage des bords (marge 3 % à l'extérieur, 2 % de chaque côté de la reliure)
  - `ocr_pdf(pdf: Path, cache_dir: Path, first: int = 1, last: int | None = None, lang: str = "fra", dpi: int = 300) -> list[str]` : un texte par page de livre, ordre gauche puis droite pour chaque page de PDF ; texte brut tesseract, mis en cache dans `cache_dir/p{page:03d}_{L|R}.txt`

**Prérequis utilisateur** : `! sudo apt install tesseract-ocr tesseract-ocr-fra`. Vérifier : `tesseract --list-langs` affiche `fra`.

- [ ] **Step 1: Write the failing tests**

```python
import subprocess
from PIL import Image
from lipogram import ocr_book
from lipogram.ocr_book import ocr_pdf, split_spread


def test_split_spread_halves_are_narrower_than_half_the_image():
    left, right = split_spread(Image.new("L", (1000, 600), 255))
    assert left.size == right.size and left.width < 500 and left.height < 600


def fake_run_factory(calls):
    def fake_run(cmd, **kw):
        calls.append(cmd[0])
        if cmd[0] == "pdftoppm":                               # last arg is the output prefix
            Image.new("L", (1000, 600), 255).save(cmd[-1] + "-001.png")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 0, f"texte {len(calls)}", "")
    return fake_run


def test_ocr_pdf_two_pages_per_pdf_page_and_cache(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ocr_book.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(ocr_book.subprocess, "run", fake_run_factory(calls))
    pages = ocr_pdf(tmp_path / "b.pdf", tmp_path / "cache", first=1, last=1)
    assert len(pages) == 2 and (tmp_path / "cache" / "p001_L.txt").exists()
    n = len(calls)
    assert ocr_pdf(tmp_path / "b.pdf", tmp_path / "cache", first=1, last=1) == pages and len(calls) == n


def test_missing_tesseract_gives_install_command(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr_book.shutil, "which", lambda name: None)
    try:
        ocr_pdf(tmp_path / "b.pdf", tmp_path / "cache")
    except RuntimeError as e:
        assert "apt install tesseract-ocr tesseract-ocr-fra" in str(e)
    else:
        raise AssertionError("expected RuntimeError")
```

- [ ] **Step 2: Run to verify failure**

Run: `../.venv/bin/python -m pytest tests/test_ocr_book.py -v`
Expected: the 3 new tests FAIL (names not defined).

- [ ] **Step 3: Implement `split_spread` and `ocr_pdf`** in `src/lipogram/ocr_book.py`
  - `import shutil, subprocess` au niveau du module (les tests patchent `ocr_book.shutil` et `ocr_book.subprocess`).
  - `ocr_pdf` : `shutil.which` pour `pdftoppm` et `tesseract`, `RuntimeError("... sudo apt install tesseract-ocr tesseract-ocr-fra")` s'il manque. Par page de PDF non entièrement en cache : `pdftoppm -f P -l P -r DPI -gray -png <tmp>/pg` (la sortie est `pg-NNN.png`, chercher le fichier par glob), `split_spread`, sauvegarder chaque moitié en PNG temporaire, `tesseract <png> stdout -l LANG --psm 6`. `last=None` = nombre de pages donné par `pdfinfo`.

- [ ] **Step 4: Run to verify pass**

Run: `../.venv/bin/python -m pytest tests/test_ocr_book.py -v`
Expected: 7 passed.

- [ ] **Step 5: Smoke sur le vrai PDF (2 pages)** — nécessite tesseract installé

Run: `../.venv/bin/python -I -c "import sys; sys.path.insert(0,'src'); from pathlib import Path; from lipogram.ocr_book import *; p=ocr_pdf(Path('data/raw/LIVRE.pdf'), Path('/tmp/claude-1000/s/981031040952/scratchpad/ocr'), first=20, last=20); [print(t[:400], '\n---', words_with_e(t)) for t in p]"`
Expected: texte français lisible de la page 42-43 du livre ; la liste `words_with_e` est vide ou ne contient que quelques mots mal lus. Si elle est longue, comparer `dpi=173` et `dpi=300` avant de continuer (choisir celui qui minimise le nombre de mots avec « e »).

- [ ] **Step 6: Commit**

```bash
git add src/lipogram/ocr_book.py tests/test_ocr_book.py
git commit -m "feat(ocr): pages de PDF vers texte (pdftoppm, tesseract, cache par page)"
```

---

### Task 3: Passages et splits par blocs

**Files:**
- Create: `src/lipogram/reverse_build.py`
- Test: `tests/test_reverse_build.py`

**Interfaces:**
- Consumes: `looks_french`, `normalize` de `lipogram.data_build` ; `SENT_SPLIT`, `WORD` de `lipogram.gutenberg` ; `is_lipogram` de `lipogram.rules`.
- Produces (constantes `DOMAIN = "lipogramme_humain"`, `ORIGIN = "human_lipogram"`) :
  - `cut_passages(paragraphs: list[str], min_words: int, max_words: int) -> list[str]`
  - `split_blocks(n_blocks: int, seed: int) -> list[str]`
  - `make_sources(texts: list[str], block_size: int, seed: int, attribution: str) -> list[dict]` : dicts `{text, domain, attribution, id, split}`, `id = sha256(normalize(text))[:12]` (comme `clean_corpus`)

- [ ] **Step 1: Write the failing tests**

```python
from collections import Counter
from lipogram.reverse_build import cut_passages, make_sources, split_blocks

S1, S2, S3 = ("Un loup mort gisait sur un sol blanc.", "Son cri fit fuir tous nos gros bisons mous.",
              "Alors, un bon vizir fit sonner un cor.")


def test_short_paragraph_merged_forward():
    p2 = "Puis il partit tout droit vers un logis lointain, sans un mot."
    assert cut_passages(["Il dit non.", p2], 8, 20) == ["Il dit non. " + p2]


def test_long_paragraph_packed_by_sentences():
    assert cut_passages([" ".join([S1, S2, S3])], 8, 20) == [f"{S1} {S2}", S3]


def test_drops_passages_with_e_or_ill_formed_or_duplicate():
    bad_e = "Pierre sut qu'il y avait un mot pour tout cela, mais il ne dit rien."
    no_end = "Il partit tout droit vers un logis lointain, sans un mot pour nous"
    assert cut_passages([bad_e, no_end, S1 + " " + S2, S1 + " " + S2], 8, 20) == [f"{S1} {S2}"]


def test_split_blocks_proportions_determinism_and_small_input():
    s = split_blocks(40, seed=1)
    assert Counter(s) == {"train": 36, "val": 2, "test": 2} and s == split_blocks(40, seed=1)
    assert set(split_blocks(5, seed=1)) == {"train"}


def test_make_sources_keeps_blocks_contiguous_and_ids_unique():
    items = make_sources([f"t{i}" for i in range(80)], block_size=20, seed=1, attribution="A, B (1999)")
    assert len({it["id"] for it in items}) == 80
    for b in range(4):
        assert len({it["split"] for it in items[b * 20:(b + 1) * 20]}) == 1
    assert items[0]["domain"] == "lipogramme_humain" and items[0]["attribution"] == "A, B (1999)"
```

- [ ] **Step 2: Run to verify failure**

Run: `../.venv/bin/python -m pytest tests/test_reverse_build.py -v`
Expected: FAIL (`ModuleNotFoundError: lipogram.reverse_build`).

- [ ] **Step 3: Implement the three functions in `src/lipogram/reverse_build.py`**
  - `cut_passages` : (1) tout paragraphe de plus de `max_words` mots est coupé par `SENT_SPLIT` puis ses phrases consécutives sont regroupées gloutonnement en morceaux de ≤ `max_words` mots (une phrase seule trop longue est abandonnée) ; (2) les morceaux de moins de `min_words` mots sont fusionnés (séparés par un espace) avec les suivants jusqu'à atteindre `min_words`, le tout abandonné si cela dépasse `max_words` ou si un reste court termine la liste ; (3) on garde un morceau seulement s'il commence par une majuscule ou l'un de `«—–`, finit par l'un de `.!?…»`, a des guillemets « » équilibrés, passe `is_lipogram` et `looks_french` ; doublons exacts (même `normalize`) supprimés, ordre conservé.
  - `split_blocks` : mélanger `range(n_blocks)` avec `random.Random(seed)`, la position `p` dans l'ordre mélangé vaut `val` si `p % 20 == 18`, `test` si `p % 20 == 19`, sinon `train` ; retourne le split par indice de bloc.
  - `make_sources` : bloc d'un texte = `i // block_size` ; `id` comme dans `clean_corpus`.

- [ ] **Step 4: Run to verify pass**

Run: `../.venv/bin/python -m pytest tests/test_reverse_build.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/lipogram/reverse_build.py tests/test_reverse_build.py
git commit -m "feat(reverse): découpe en passages et splits par blocs contigus"
```

---

### Task 4: Réécriture par l'enseignant et lignes de journal

**Files:**
- Modify: `src/lipogram/reverse_build.py`
- Test: `tests/test_reverse_build.py`

**Interfaces:**
- Consumes: `Teacher`, `ask_json`, `BudgetExceeded`, `TeacherError` de `lipogram.data_build` ; `DOMAIN`, `ORIGIN` (Task 3) ; `is_lipogram`, `normalize`.
- Produces:
  - `reverse_system() -> str`
  - `rewrite_normal(teacher: Teacher, texts: list[str], system: str | None = None) -> list[str | None]` : `None` pour une réponse absente, identique au texte (après `normalize`), ou sans aucun « e »
  - `reverse_rows(sources: list[dict], rewrites: list[str | None]) -> list[dict]` : une ligne de journal par réécriture non `None`, `{id, domain, split, attribution, source: rewrite, target: text, repairs: 0, origin: ORIGIN}`
  - `iter_pairs(sources: list[dict], done_ids: set[str], teacher: Teacher, batch_size: int, workers: int = 1, limit: int | None = None) -> Iterator[list[dict]]` : saute les `done_ids`, prend au plus `limit` nouvelles sources, un lot de lignes par lot de `batch_size` (ordre conservé, fenêtres de `workers` lots en parallèle comme `build_pairs`) ; sur `BudgetExceeded`/`TeacherError` il affiche l'erreur sur stderr et s'arrête sans perdre les lots déjà rendus

- [ ] **Step 1: Write the failing tests**

```python
import json
from lipogram.data_build import Teacher, TeacherError
from lipogram.reverse_build import ORIGIN, iter_pairs, reverse_rows, reverse_system, rewrite_normal

SRC = [{"text": f"Un loup mort gisait sur un sol {i}.", "domain": "lipogramme_humain", "attribution": "A",
        "id": f"id{i}", "split": "train"} for i in range(4)]


def runner_for(answers_by_call):
    it = iter(answers_by_call)
    def run(system, prompt, model, effort):
        a = next(it)
        if isinstance(a, Exception):
            raise a
        return {"result": json.dumps(a)}
    return run


def test_system_prompt_has_no_lipogram_constraint_and_asks_json():
    s = reverse_system()
    assert "JSON" in s and "AUCUNE lettre" not in s


def test_rewrite_normal_rejects_copy_lipogram_and_missing(tmp_path):
    texts = [f"Un loup mort gisait sur un sol {i}." for i in range(1, 5)]
    answers = {"1": "Un loup est mort sur le sol.",      # kept
               "2": texts[1],                             # copy of the passage
               "3": "Un loup mort sur un sol blanc."}    # no « e » at all
    t = Teacher("m", tmp_path, 5, runner=runner_for([answers]))                # key "4" is absent
    assert rewrite_normal(t, texts) == ["Un loup est mort sur le sol.", None, None, None]


def test_reverse_rows_shape():
    rows = reverse_rows(SRC[:2], ["Un loup est mort.", None])
    assert rows == [{"id": "id0", "domain": "lipogramme_humain", "split": "train", "attribution": "A",
                     "source": "Un loup est mort.", "target": SRC[0]["text"], "repairs": 0, "origin": "human_lipogram"}]


def test_iter_pairs_skips_done_resumes_and_survives_teacher_error(tmp_path):
    ok = {"1": "Réécriture un.", "2": "Réécriture deux."}
    t = Teacher("m", tmp_path, 5, runner=runner_for([ok, TeacherError("rate limit"), TeacherError("rate limit")]))
    batches = list(iter_pairs(SRC, done_ids={"id0"}, teacher=t, batch_size=2))
    assert [[r["id"] for r in b] for b in batches] == [["id1", "id2"]]   # batch 2 (id3) failed, batch 1 kept
```

- [ ] **Step 2: Run to verify failure**

Run: `../.venv/bin/python -m pytest tests/test_reverse_build.py -v`
Expected: the 4 new tests FAIL (names not defined).

- [ ] **Step 3: Implement the four functions in `src/lipogram/reverse_build.py`**
  - `reverse_system()` : texte en français, sans la règle de lipogramme : l'enseignant reçoit des extraits d'un roman écrit sans la lettre « e », les réécrit en français courant et naturel (tous les mots permis), même sens, mêmes noms propres tels quels, longueur 90 à 120 % de l'extrait, sans résumer ni ajouter ; protocole `{"1": texte, ...}` → objet JSON de mêmes clés, aucun autre texte (même formulation que la fin de `teacher_system`).
  - `rewrite_normal` : `keys = [str(i + 1) ...]`, `ask_json(teacher, system, json.dumps(dict(zip(keys, texts)), ensure_ascii=False), keys)` ; pas de tour de réparation.
  - `iter_pairs` : réutiliser le motif de fenêtres du `ThreadPoolExecutor` de `build_pairs` (`scripts/build_data.py`).

- [ ] **Step 4: Run to verify pass**

Run: `../.venv/bin/python -m pytest tests/test_reverse_build.py -v`
Expected: 9 passed.

- [ ] **Step 5: Commit**

```bash
git add src/lipogram/reverse_build.py tests/test_reverse_build.py
git commit -m "feat(reverse): réécriture par l'enseignant et lignes de journal du sens inverse"
```

---

### Task 5: Garde-fous dans `build_data.py`

**Files:**
- Modify: `scripts/build_data.py` (`repair_journal`, `write_sft`, nouvelle fonction `repair_candidates`)
- Test: `tests/test_journal.py`

**Interfaces:**
- Consumes: `ORIGIN` de `lipogram.reverse_build` (importé dans `build_data.py`) ; `needs_repair` de `lipogram.data_build`.
- Produces: `repair_candidates(journal: dict[str, dict], bounds: tuple[float, float]) -> list[dict]` : lignes à envoyer à `repair`, hors `origin == ORIGIN`.

- [ ] **Step 1: Write the failing test** in `tests/test_journal.py`

```python
from build_data import repair_candidates


def test_human_lipogram_rows_are_never_repair_candidates():
    bad = {"source": "Un chat dort.", "target": "Le chat dort.", "repairs": 0}          # « e » in target: fixable normally
    j = {"a": {**bad, "id": "a"}, "b": {**bad, "id": "b", "origin": "human_lipogram"}}
    assert [r["id"] for r in repair_candidates(j, (0.7, 1.3))] == ["a"]
```

- [ ] **Step 2: Run to verify failure**

Run: `../.venv/bin/python -m pytest tests/test_journal.py -v`
Expected: FAIL (`ImportError: cannot import name 'repair_candidates'`).

- [ ] **Step 3: Implement**
  - `repair_candidates` dans `scripts/build_data.py` ; `repair_journal` l'utilise à la place de sa liste en compréhension `todo`.
  - Dans `write_sft`, `meta["origin"]` devient `d.get("origin", "teacher")`.
  - `grep -rn "origin" src scripts` : vérifier qu'aucun code d'entraînement ne suppose `origin == "teacher"` ; sinon l'adapter dans cette task.

- [ ] **Step 4: Run the whole suite**

Run: `../.venv/bin/python -m pytest -q -m "not slow"`
Expected: tout passe (aucun test existant cassé).

- [ ] **Step 5: Commit**

```bash
git add scripts/build_data.py tests/test_journal.py
git commit -m "feat(data): les lignes human_lipogram ne sont jamais réparées, origin conservée dans sft/"
```

---

### Task 6: Script `scripts/build_reverse.py`

**Files:**
- Create: `scripts/build_reverse.py`
- Test: `tests/test_reverse_build.py` (test d'ignorance git)

**Interfaces:**
- Consumes: `ocr_pdf`, `book_paragraphs`, `words_with_e` (Tasks 1-2) ; `cut_passages`, `make_sources`, `reverse_system`, `iter_pairs`, `reverse_rows` (Tasks 3-4) ; `make_teacher`, `load_journal`, `journal_file` de `build_data` (import depuis `scripts/`, comme `tests/test_journal.py`) ; `configs/data.yaml` (`corpus.min_words`, `corpus.max_words`, `teacher.*`).
- Produces: CLI
  - `python scripts/build_reverse.py ocr --pdf PATH --attribution "Auteur, Titre (année)" [--first-page N] [--last-page M] [--block-size 20] [--seed 20261208] [--page-alert 0.02]` → écrit `data/processed/reverse_sources.jsonl` et imprime : nombre de pages, pages dont la part de mots avec « e » dépasse `--page-alert` (numéro de page de livre), passages gardés, part des mots conservés, répartition des splits.
  - `python scripts/build_reverse.py pairs [--limit N]` → ajoute les lignes à `data/processed/rewrites_reverse.jsonl` (écriture après chaque lot, `flush`), saute les `id` déjà dans le journal (`load_journal()`), puis imprime « lance `python scripts/build_data.py pairs --limit 0` pour régénérer sft/ ».

- [ ] **Step 1: Write the failing test** (les fichiers générés restent hors de git)

```python
import subprocess

def test_generated_files_are_git_ignored():
    for f in ("data/processed/reverse_sources.jsonl", "data/processed/rewrites_reverse.jsonl", "data/cache/ocr/p001_L.txt"):
        assert subprocess.run(["git", "check-ignore", "-q", f]).returncode == 0, f
```

- [ ] **Step 2: Run** `../.venv/bin/python -m pytest tests/test_reverse_build.py::test_generated_files_are_git_ignored -v`
Expected: PASS déjà (le `.gitignore` couvre ces chemins) ; le test verrouille ce contrat contre un futur changement de `.gitignore`.

- [ ] **Step 3: Implement `scripts/build_reverse.py`** : `argparse` à deux sous-commandes ; `ocr` enchaîne `ocr_pdf(pdf, Path("data/cache/ocr"), first, last)` → `book_paragraphs` → `cut_passages` → `make_sources` ; `pairs` lit `reverse_sources.jsonl`, `make_teacher(cfg["teacher"])`, `iter_pairs(sources, set(load_journal()), teacher, cfg["teacher"]["batch_size"], cfg["teacher"].get("workers", 1), limit)` et `reverse_rows` pour chaque lot, avec `rewrite_normal` appelé par `iter_pairs`. Le champ `attribution` de chaque source vient de l'argument `--attribution`.

- [ ] **Step 4: Run the suite** `../.venv/bin/python -m pytest -q -m "not slow"` → tout passe.

- [ ] **Step 5: Commit**

```bash
git add scripts/build_reverse.py tests/test_reverse_build.py
git commit -m "feat(reverse): script ocr + pairs pour le sens inverse"
```

---

### Task 7: Exécution réelle et décision documentée

**Files:**
- Modify: `docs/decisions.md` (entrée 25 : sens inverse, contenu sans nom de livre)

Étapes manuelles, avec arrêt si un critère n'est pas rempli. Elles consomment l'abonnement de l'enseignant (≈ 100 appels par fenêtre de 5 h ; ≈ 100 lots pour ≈ 1000 passages).

- [ ] **Step 1: OCR complet**

Run: `../.venv/bin/python scripts/build_reverse.py ocr --pdf "data/raw/LIVRE.pdf" --attribution "Auteur, Titre (année)"`
Expected : au moins 70 % des mots du livre conservés dans les passages et ≈ 1000 passages. Sinon, retravailler `dpi` / prétraitement d'image dans `ocr_pdf` (Task 2) et relancer ; ne pas passer à l'enseignant avec un OCR bruité. Lire à l'œil 10 passages tirés de `reverse_sources.jsonl`.

- [ ] **Step 2: Essai enseignant sur 10 passages**

Run: `../.venv/bin/python scripts/build_reverse.py pairs --limit 10`
Expected : 10 lignes dans `rewrites_reverse.jsonl`. Lire les 10 paires : la réécriture garde le sens, sans ajout ni résumé. Sinon, ajuster `reverse_system()` (le cache tient compte du prompt) et supprimer les lignes d'essai du journal avant de relancer.

- [ ] **Step 3: Lot complet puis refiltrage**

Run: `../.venv/bin/python scripts/build_reverse.py pairs` puis `../.venv/bin/python scripts/build_data.py pairs --limit 0`
Expected : `data/processed/sft/build_report.json` montre l'augmentation de `kept` ; compter dans `rejected.jsonl` les raisons des lignes `origin == "human_lipogram"` (en particulier `unknown_words`) et les noter dans la décision 25. Vérifier `git status` : aucun fichier de `data/` ni de nom de livre à ajouter.

- [ ] **Step 4: Documenter et commiter**

Ajouter la décision 25 à `docs/decisions.md` (sens inverse, OCR tesseract, splits par blocs, rejets constatés, aucun nom de livre ; fichiers locaux).

```bash
git add docs/decisions.md
git commit -m "docs: décision 25, données du sens inverse"
```
