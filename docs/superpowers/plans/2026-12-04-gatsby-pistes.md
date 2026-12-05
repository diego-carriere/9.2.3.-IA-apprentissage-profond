# Pistes tirées de « Gatsby without the 'E' » : plan d'implémentation

> **Pour les agents :** sous-skill REQUIS : superpowers:subagent-driven-development (recommandé) ou superpowers:executing-plans, tâche par tâche. Les étapes utilisent des cases à cocher (`- [ ]`).

**But :** enregistrer les choix de l'article Gatsby, écrire l'analyse pour le rapport, et ajouter au benchmark les lignes de référence (A), la grammaire (B), les intervalles de confiance (C), le best-of-n (D) et le décodage de l'article (H).

**Architecture :** même découpage que le benchmark. La logique testable va dans `src/lipogram/` (`rules.py`, `bench.py`, `metrics.py`, `rerank.py`, `generate.py`), et `scripts/bench.py` reste une CLI mince. Toutes les nouveautés s'ajoutent : nouvelles colonnes, nouvelles variantes dans `configs/bench.yaml`, une sous-commande `baselines`. Les colonnes existantes ne changent pas.

**Stack :** Python ≥ 3.12, PyTorch, transformers 5.23, sentence-transformers 6.3, pytest. Une seule nouvelle dépendance : `language_tool_python`, qui demande Java ≥ 17 (Java 25 est installé sur ce PC).

**Spec :** `docs/superpowers/specs/2026-12-04-gatsby-pistes-design.md`

## Contraintes globales

- Pas de ligne `Co-Authored-By: Claude …` dans les commits (CLAUDE.md).
- Ne jamais commiter `bench/outputs/`, `bench/replies/`, `rendus/` ni `docs/*.pdf` (travail de l'utilisateur, non suivi par git). Ne commiter que les fichiers nommés dans chaque tâche.
- Ne jamais relancer l'enseignant ni toucher `data/processed/` : les 2 880 sources ne sont pas régénérées.
- Ne pas toucher au jeu figé (`data/eval/`), ni à `configs/sem_sim_calib.json`, ni à `configs/sft.yaml`.
- `no_repeat_ngram_size` reste à 0 et `repetition_penalty` à 1,0 (décision 6). La nouvelle interdiction de répéter ne porte que sur les tokens générés.
- Embedder de sélection du best-of-n : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. La notation garde e5 (`intfloat/multilingual-e5-small`) et CroissantLLM.
- Bootstrap : 1 000 tirages, graine 0, percentiles 2,5 et 97,5.
- Grammaire : erreurs LanguageTool `"fr"` pour 100 mots (`LEX_PART`, au moins 2 lettres), sans orthographe ni typographie.
- Nouvelles variantes : `masque-beam20` (20 faisceaux, `no_repeat_output` 3), `masque-best16` (16 sorties échantillonnées), `masque-beam20-best16` (20 faisceaux, 16 retenus, `no_repeat_output` 3).
- Les 4 modèles locaux passent à `load_in_4bit: false` (PC GPU de 20 Go).
- Base de départ : `pytest -q` → 111 tests verts.

## Points de vigilance

1. **Anciens fichiers de scores** (sans `gm_100w_mean` ni `_ci`) : `table` affiche « — » au lieu de planter sur une `KeyError`. → `test_render_table_tolerates_old_scores` (tâche 3).
2. **Sortie faite uniquement de ponctuation ou de mots d'une lettre** : `gm_100w` vaut NaN, sans division par zéro. → `test_grammar_per_100w` (tâche 4).
3. **Sorties vides ou manquantes** : elles ne sont jamais envoyées à LanguageTool, et `gm_100w` y vaut NaN. → `test_score_items_grammar_only_live_outputs` (tâche 4).
4. **Embedder de sélection autre qu'e5** : `candidate_rows` avec un `floor` explicite ne déclenche pas l'assertion de calibration d'e5. → `test_candidate_rows_with_explicit_floor` (tâche 5).
5. **Trigramme présent dans le prompt** : il reste autorisé dans la sortie, contrairement au processeur de transformers. → `test_output_no_repeat_ignores_prompt` (tâche 6).

---

### Task 0 : prérequis

- [ ] **Étape 1 :** `git status --short`. Attendu : seuls `bench/outputs/`, `bench/replies/`, `rendus/` et le PDF apparaissent, en non suivis. Si un fichier suivi est modifié, **s'arrêter** et demander à l'utilisateur.
- [ ] **Étape 2 :** `source ../.venv/bin/activate && pytest -q`. Attendu : `111 passed`.

### Task 1 : extraction de l'article (`docs/gatsby_paper.md`)

**Fichiers :**
- Créer : `docs/gatsby_paper.md`
- Modifier : `bench/gatsby_reference.md` (une ligne de renvoi)

- [ ] **Étape 1 :** relire la source https://arxiv.org/html/2505.20501v2 (agent `web-fetch`). Relever le texte exact de chaque point listé dans la spec, section « 1. `docs/gatsby_paper.md` », et de chacune des 12 incohérences de l'annexe.
- [ ] **Étape 2 :** écrire `docs/gatsby_paper.md` en français, avec ces sections : 1. Tâche ; 2. Données ; 3. Méthodes, dans l'ordre de l'article (méthodes de référence, puis fine-tuning, beam search contraint, multisélection, choix des LLM, post-traitement) ; 4. Métriques ; 5. Ablation ; 6. Expérience des lettres ; 7. Tableaux 2 et 3 complets, et Tableau 4 décrit ; 8. Exemples qualitatifs (citations courtes) ; 9. Conclusions, limites, éthique (aucune déclaration) ; 10. Disponibilité du code et matériel ; 11. Les 12 incohérences. Écrire « non précisé » quand l'article ne dit rien. Les citations en anglais restent courtes et entre guillemets.
- [ ] **Étape 3 :** relire chaque nombre face à la source : Tableau 2 (identique à `bench/gatsby_reference.md`), Tableau 3 (M 0,69/35,04/0,88/−4,00 ; M–FT 0,23/63,17/26,47/−2,21 ; M–(MS,BS) 0,42/35,74/0,93/−3,62 ; M–PS 0,43/36,53/2,37/−4,00), 20 faisceaux, n-gram de 3, 47 094 mots, « first 200 paragraphs », noms exacts des modèles (Llama2-7b-chat-hf, Llama3-8b-Instruct, T5-small, paraphrase-MiniLM-L6-v2). Si un nombre diffère de la spec, la source fait foi : le signaler dans le rapport final.
- [ ] **Étape 4 :** ajouter sous le titre de `bench/gatsby_reference.md` : « Extraction complète des choix de l'article : `docs/gatsby_paper.md`. »
- [ ] **Étape 5 :** commiter.

```bash
git add docs/gatsby_paper.md bench/gatsby_reference.md
git commit -m "docs: extraction complète des choix de Gatsby without the 'E'"
```

### Task 2 : A, lignes de référence Original et E-Delete

**Fichiers :**
- Modifier : `src/lipogram/rules.py`, `src/lipogram/bench.py`, `scripts/bench.py`
- Tester : `tests/test_rules.py`, `tests/test_bench.py`

**Interfaces :**
- Produit : `rules.strip_forbidden(text: str, forbidden: frozenset[str] = FORBIDDEN_CHARS) -> str` ; `bench.baseline_outputs(items: list[dict]) -> dict[str, dict[str, str]]` (clés `"original__copie"` et `"e-delete__suppression"`, puis id → sortie) ; `bench.forbidden_word_share(items: list[dict]) -> float`.

- [ ] **Étape 1 : écrire les tests qui échouent**

```python
# tests/test_rules.py
def test_strip_forbidden():
    assert strip_forbidden("Été") == "t"
    assert strip_forbidden("Un chat noir.") == "Un chat noir."
    assert strip_forbidden(unicodedata.normalize("NFD", "élève")) == "lv"
    assert strip_forbidden("cœur ŒUVRE") == "cur UVR"

# tests/test_bench.py
def test_baseline_outputs():
    items = bench.load_bench()
    out = bench.baseline_outputs(items)
    assert set(out) == {"original__copie", "e-delete__suppression"}
    assert out["original__copie"] == {it["id"]: it["text"] for it in items}
    assert all(is_lipogram(t) for t in out["e-delete__suppression"].values())
    assert list(out["e-delete__suppression"]) == [it["id"] for it in items]

def test_forbidden_word_share():
    assert bench.forbidden_word_share([{"text": "Le chat dort"}]) == pytest.approx(1 / 3)
```

(`is_lipogram` est importé depuis `lipogram.rules` dans `tests/test_bench.py`.)

- [ ] **Étape 2 :** `pytest tests/test_rules.py tests/test_bench.py -q`. Attendu : ÉCHEC (`ImportError` / `AttributeError`).
- [ ] **Étape 3 : implémenter.**
  - `strip_forbidden` : normaliser en NFC, puis retirer les indices donnés par `forbidden_positions` (même définition que `is_lipogram`).
  - `forbidden_word_share` : part des mots (`[^\W\d_]+`) de tous les textes qui contiennent un caractère interdit (`has_forbidden`).
  - `scripts/bench.py` : sous-commande `baselines`. Elle écrit chaque entrée de `baseline_outputs(load_bench())` dans `bench/outputs/<clé>.jsonl` (lignes `{"id", "output"}`, même format que `cmd_parse`), puis affiche `part des mots avec un caractère interdit : X.X %`.
- [ ] **Étape 4 :** `pytest -q`. Attendu : tout est vert.
- [ ] **Étape 5 :** `python scripts/bench.py baselines`. Attendu : deux fichiers de 100 lignes, et la part affichée. **Noter cette part** pour la tâche 8.
- [ ] **Étape 6 :** commiter (sans `bench/outputs/`).

```bash
git add src/lipogram/rules.py src/lipogram/bench.py scripts/bench.py tests/test_rules.py tests/test_bench.py
git commit -m "bench: lignes de référence original et e-delete (sous-commande baselines)"
```

### Task 3 : C, intervalles de confiance

**Fichiers :**
- Modifier : `src/lipogram/bench.py` (`aggregate`, `render_table`)
- Tester : `tests/test_bench.py`

**Interfaces :**
- Produit : `bench.bootstrap_ci(values: list[float], n: int = 1000, seed: int = 0) -> tuple[float, float]`. `aggregate(...)` ajoute `"success_rate_ci"` et `"sem_sim_mean_ci"`, chacun une liste `[bas, haut]` (sérialisable en JSON).

- [ ] **Étape 1 : écrire les tests qui échouent**

```python
def test_bootstrap_ci():
    vals = [0.0] * 40 + [1.0] * 60
    lo, hi = bench.bootstrap_ci(vals)
    assert lo <= 0.6 <= hi and hi - lo < 0.25
    assert bench.bootstrap_ci(vals) == (lo, hi)                       # déterministe
    assert bench.bootstrap_ci([0.3] * 10) == pytest.approx((0.3, 0.3))
    assert all(math.isnan(x) for x in bench.bootstrap_ci([]))

def test_aggregate_has_ci():
    items = bench.load_bench()[:20]
    outs = {it["id"]: {"output": "Un chat dort sur un divan."} for it in items[:12]}
    agg = bench.aggregate(bench.score_items(items, outs, lambda s, o: [0.9] * len(o), lambda t: [-2.0] * len(t)), 0.25)
    lo, hi = agg["success_rate_ci"]
    assert lo <= agg["success_rate"] <= hi and len(agg["sem_sim_mean_ci"]) == 2

def test_render_table_shows_ci():
    agg = {"success_rate": 0.5, "success_rate_ci": [0.4, 0.6], "lipogram_rate": 1.0, "sem_sim_mean": 0.4,
           "sem_sim_mean_ci": [0.35, 0.45], "fluency_mean": -2.0, "oov_rate_mean": 0.01, "len_in_range": 0.9,
           "degenerate_rate": 0.0}
    sc = {"ref": "r", "overall": agg, "by_kind": {k: agg for k in bench.KINDS}}
    assert "0.500 [0.400–0.600]" in bench.render_table({"m__v": sc}, {})

def test_render_table_tolerates_old_scores():
    agg = {"success_rate": 0.5, "lipogram_rate": 1.0, "sem_sim_mean": 0.4, "fluency_mean": -2.0,
           "oov_rate_mean": 0.01, "len_in_range": 0.9, "degenerate_rate": 0.0}
    sc = {"ref": "r", "overall": agg, "by_kind": {k: agg for k in bench.KINDS}}
    md = bench.render_table({"m__v": sc}, {})
    assert "| m / v | 0.500 |" in md                                    # pas d'intervalle, pas de plantage
```

- [ ] **Étape 2 :** `pytest tests/test_bench.py -q`. Attendu : ÉCHEC.
- [ ] **Étape 3 : implémenter.**
  - `bootstrap_ci` : `random.Random(seed)`, `n` moyennes de tirages avec remise de même taille, percentiles 2,5 et 97,5 des moyennes triées. `(nan, nan)` pour une liste vide.
  - `aggregate` : intervalles sur `[float(ok) …]` et sur `[r["sem_sim"] …]`.
  - `render_table` : lire chaque cellule avec `.get(k)`. Si `f"{k}_ci"` existe, la cellule devient `f"{v:.3f} [{lo:.3f}–{hi:.3f}]"`.
- [ ] **Étape 4 :** `pytest -q`. Attendu : tout est vert, `test_render_table_has_three_tables_and_appendix` compris.
- [ ] **Étape 5 :** commiter.

```bash
git add src/lipogram/bench.py tests/test_bench.py
git commit -m "bench: intervalles bootstrap à 95 % sur success_rate et sem_sim_mean"
```

### Task 4 : B, grammaire LanguageTool

**Fichiers :**
- Modifier : `src/lipogram/metrics.py`, `src/lipogram/bench.py`, `scripts/bench.py` (`cmd_score`), `requirements.txt`, `requirements-bench.txt`
- Tester : `tests/test_metrics_rerank.py`, `tests/test_bench.py`

**Interfaces :**
- Consomme : `render_table` qui tolère les clés absentes (tâche 3).
- Produit : `metrics.load_grammar_tool()` (renvoie un `language_tool_python.LanguageTool`) ; `metrics.grammar_per_100w(texts: list[str], tool) -> list[float]` ; `bench.score_items(items, outputs, sim_fn, flu_fn, gm_fn=None)`, qui ajoute `"gm_100w"` à chaque ligne ; `score_rows` résume `gm_100w` quand la clé existe ; `_OVERALL` gagne `"gm_100w_mean"`.

- [ ] **Étape 1 : installer.** `pip install language_tool_python`, puis régénérer `requirements.txt` avec la commande de CLAUDE.md. `git diff requirements.txt` ne doit montrer **que** `language_tool_python` et ses dépendances ; si d'autres versions bougent, les remettre. Ajouter `language_tool_python==<même version>` à `requirements-bench.txt`.
- [ ] **Étape 2 : relever les catégories.** Avec `LanguageTool("fr")` et `disable_spellchecking()`, vérifier 20 textes de `bench100.jsonl` et afficher `Counter((m.category, m.ruleId) for m in matches)`. Choisir les catégories de typographie ou d'espaces à exclure (conventions Gutenberg : espaces avant « ; : ! ? », tirets de dialogue, guillemets). **Noter** les identifiants retenus pour la décision 25.
- [ ] **Étape 3 : écrire les tests qui échouent**

```python
# tests/test_metrics_rerank.py
class _FakeTool:
    def check(self, text):
        return ["m"] * text.count("!")

def test_grammar_per_100w():
    got = grammar_per_100w(["Un chat dort sur un divan !!!", "", "a ! ?"], _FakeTool())
    assert got[0] == pytest.approx(50.0)                 # 3 erreurs / 6 mots d'au moins 2 lettres
    assert math.isnan(got[1]) and math.isnan(got[2])

# tests/test_bench.py
def test_score_items_grammar_only_live_outputs():
    items = bench.load_bench()[:3]
    outs = {items[0]["id"]: {"output": "Un chat dort."}, items[1]["id"]: {"output": "  "}}
    seen = []
    gm = lambda t: (seen.extend(t), [2.5] * len(t))[1]
    rows = bench.score_items(items, outs, lambda s, o: [0.9] * len(o), lambda t: [-2.0] * len(t), gm)
    assert seen == ["Un chat dort."] and rows[0]["gm_100w"] == 2.5
    assert math.isnan(rows[1]["gm_100w"]) and math.isnan(rows[2]["gm_100w"])
    assert bench.aggregate(rows, 0.25)["gm_100w_mean"] == 2.5

def test_score_items_without_grammar_unchanged():
    items = bench.load_bench()[:1]
    rows = bench.score_items(items, {items[0]["id"]: {"output": "Un chat."}}, lambda s, o: [0.9], lambda t: [-2.0])
    assert math.isnan(rows[0]["gm_100w"])
```

- [ ] **Étape 4 :** `pytest tests/test_metrics_rerank.py tests/test_bench.py -q`. Attendu : ÉCHEC.
- [ ] **Étape 5 : implémenter.**
  - `grammar_per_100w` : `100 * len(tool.check(t)) / nb_mots`, NaN si aucun mot d'au moins 2 lettres.
  - `load_grammar_tool` : `LanguageTool("fr")`, puis `disable_spellchecking()`, puis `disabled_categories` = catégories de l'étape 2.
  - `score_items` : `gm_100w` vaut NaN par défaut, et `gm_fn(textes vivants)` est appelé seulement si `gm_fn` est donné.
  - `score_rows` : ajouter `"gm_100w"` au tuple des clés résumées.
  - `cmd_score`, dans cet ordre :
    1. lire tous les fichiers de sorties ;
    2. `load_grammar_tool()` sur l'ensemble des sorties non vides, distinctes ;
    3. `tool.close()` ;
    4. **ensuite seulement**, charger CroissantLLM et e5 ;
    5. passer `gm_fn = lambda t: [cache[x] for x in t]`.
- [ ] **Étape 6 :** `pytest -q`. Attendu : tout est vert.
- [ ] **Étape 7 :** commiter.

```bash
git add src/lipogram/metrics.py src/lipogram/bench.py scripts/bench.py requirements.txt requirements-bench.txt \
        tests/test_metrics_rerank.py tests/test_bench.py
git commit -m "bench: erreurs de grammaire LanguageTool pour 100 mots (gm_100w)"
```

### Task 5 : D, sélection du best-of-n indépendante de la notation

**Fichiers :**
- Modifier : `src/lipogram/rerank.py`, `src/lipogram/metrics.py` (`sem_sim_raw`), `scripts/eval.py`, `scripts/calibrate_sem_sim.py`
- Tester : `tests/test_metrics_rerank.py`

**Interfaces :**
- Produit : `rerank.candidate_rows(item: dict, cands: list[dict], model, tok, embedder, floor: float | None = None) -> list[dict]`. C'est le corps actuel de `scripts/eval.py`, déplacé, avec `floor` transmis à `sem_sim`. Dans `sem_sim_raw`, le préfixe `"query: "` n'est mis que si `"e5"` figure dans `getattr(embedder, "lipogram_name", EMBEDDER)`. Dans `calibrate_sem_sim.py`, `unrelated_raw(embedder, rnd) -> tuple[list[tuple[str, str]], list[float]]` et l'option `--embedder NOM`.

- [ ] **Étape 1 : écrire les tests qui échouent**

```python
class _RecordingEmbedder:
    def __init__(self, name):
        self.lipogram_name, self.seen = name, []
    def encode(self, xs, **_):
        self.seen += xs
        return torch.nn.functional.normalize(torch.ones(len(xs), 2), dim=-1)

def test_sem_sim_raw_prefix_only_for_e5():
    e5, mini = _RecordingEmbedder("intfloat/multilingual-e5-small"), _RecordingEmbedder("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    sem_sim_raw(["a"], ["b"], e5), sem_sim_raw(["a"], ["b"], mini)
    assert e5.seen == ["query: a", "query: b"] and mini.seen == ["a", "b"]

def test_candidate_rows_with_explicit_floor(monkeypatch):
    monkeypatch.setattr("lipogram.rerank.fluency", lambda outs, model, tok: [-1.0] * len(outs))
    emb = _RecordingEmbedder("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    rows = candidate_rows({"id": "x", "kind": "phrases", "text": "Un chat dort."},
                          [{"text": "Un chat dort.", "truncated": False}, {"text": "", "truncated": True}],
                          None, None, emb, floor=0.5)
    assert [r["sem_sim"] for r in rows] == pytest.approx([1.0, 1.0])  # pas d'AssertionError de calibration e5
    assert rows[1]["degenerate"] == "empty" and rows[0]["fluency"] == -1.0
```

- [ ] **Étape 2 :** `pytest tests/test_metrics_rerank.py -q`. Attendu : ÉCHEC.
- [ ] **Étape 3 : implémenter.** Déplacer `candidate_rows` sans changer son corps, en ajoutant le paramètre `floor`. `scripts/eval.py` l'importe depuis `lipogram.rerank`. Modifier le préfixe de `sem_sim_raw`.
- [ ] **Étape 4 :** `calibrate_sem_sim.py` :
  - extraire `unrelated_raw(embedder, rnd)` (les 3 premières lignes de calcul de `calibrate`) ; `calibrate` l'appelle et garde exactement la même suite ;
  - l'option `--embedder NOM` : si `NOM != EMBEDDER`, afficher seulement `floor` et l'écart-type de `unrelated_raw(load_embedder(NOM, "cpu"), random.Random(0))`, sans écrire `CALIB` ni appeler `teacher_pairs()`.
- [ ] **Étape 5 :** `pytest -q`. Attendu : tout est vert.
- [ ] **Étape 6 :** `python scripts/calibrate_sem_sim.py --embedder sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. Attendu : un plancher s'affiche, et `git diff --stat configs/sem_sim_calib.json` est vide. **Noter le plancher** pour la tâche 7.
- [ ] **Étape 7 :** commiter.

```bash
git add src/lipogram/rerank.py src/lipogram/metrics.py scripts/eval.py scripts/calibrate_sem_sim.py tests/test_metrics_rerank.py
git commit -m "rerank: candidate_rows partagé, embedder de sélection calibrable, préfixe query réservé à e5"
```

### Task 6 : H, pas de répétition dans la sortie

**Fichiers :**
- Modifier : `src/lipogram/generate.py`
- Tester : `tests/test_generate.py`

**Interfaces :**
- Produit : `generate.OutputNoRepeatNGram(ngram_size: int, prompt_len: int)`, sous-classe de `transformers.NoRepeatNGramLogitsProcessor`, dont `__call__` délègue sur `input_ids[:, prompt_len:]`. `generate(..., no_repeat_output: int = 0)` : si > 0, ajoute `OutputNoRepeatNGram(no_repeat_output, enc["input_ids"].shape[1])` à `logits_processor`.

- [ ] **Étape 1 : écrire les tests qui échouent**

```python
def test_output_no_repeat_ignores_prompt():
    ids = torch.tensor([[5, 6, 7, 1, 5, 6]])                                   # prompt [5,6,7,1], sortie [5,6]
    assert not torch.isinf(OutputNoRepeatNGram(3, prompt_len=4)(ids, torch.zeros(1, 10))[0, 7])
    assert torch.isinf(NoRepeatNGramLogitsProcessor(3)(ids, torch.zeros(1, 10))[0, 7])  # transformers voit le prompt

def test_output_no_repeat_bans_generated_trigram():
    out = OutputNoRepeatNGram(3, prompt_len=2)(torch.tensor([[9, 9, 5, 6, 7, 5, 6]]), torch.zeros(1, 10))
    assert torch.isinf(out[0, 7]) and torch.isinf(out).sum() == 1

@pytest.mark.slow
def test_random_model_beam_no_repeat_output_is_wired(tiny, monkeypatch):
    model, tok, mask = tiny
    seen = []                                       # nombre de tokens générés vus par le processeur à chaque étape
    monkeypatch.setattr(OutputNoRepeatNGram, "__call__", lambda self, ids, s: (seen.append(ids.shape[1] - self.prompt_len), s)[1])
    out = generate(model, tok, "Le soleil se lève sur la mer.", mask, n=2, num_beams=4, no_repeat_output=3)
    assert len(out) == 2 and all(is_lipogram(c["text"]) for c in out)
    assert seen and min(seen) == 0                  # branché, et prompt_len = longueur exacte du prompt
```

La propriété elle-même (trigramme du prompt autorisé, trigramme généré interdit) est prouvée par les deux tests unitaires ci-dessus.

- [ ] **Étape 2 :** `pytest tests/test_generate.py -q`. Attendu : ÉCHEC (`ImportError`).
- [ ] **Étape 3 :** implémenter la sous-classe et le paramètre. Compléter la docstring de `generate` : `no_repeat_output` ne regarde que la sortie, il est donc compatible avec la décision 6.
- [ ] **Étape 4 :** `pytest -q`. Attendu : tout est vert, tests `slow` compris.
- [ ] **Étape 5 :** commiter.

```bash
git add src/lipogram/generate.py tests/test_generate.py
git commit -m "generate: no_repeat_output, interdiction des trigrammes répétés limitée à la sortie"
```

### Task 7 : D + H dans le benchmark, et passage en bf16

**Fichiers :**
- Modifier : `configs/bench.yaml`, `scripts/bench.py` (`cmd_gen`)

**Interfaces :**
- Consomme : `rerank.candidate_rows(..., floor=...)` (tâche 5), `rerank.best_of_n`, `generate(..., no_repeat_output=..., fewshot=...)` (tâche 6), `metrics.load_embedder`.

- [ ] **Étape 1 : `configs/bench.yaml`.**
  - Les 4 modèles locaux passent à `load_in_4bit: false`.
  - Ajouter les variantes :
    ```yaml
    masque-beam20: {mask: true, num_beams: 20, no_repeat_output: 3}
    masque-best16: {mask: true, num_beams: 1, n: 16}
    masque-beam20-best16: {mask: true, num_beams: 20, n: 16, no_repeat_output: 3}
    ```
  - Ajouter `select_embedder: {name: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2, floor: <plancher de la tâche 5>}`.
  - Ajouter deux entrées commentées sous `local_models`, avec une ligne d'explication (décision 25) : `# <base>-zs: {hf: <hf de la base>, dtype: bfloat16, load_in_4bit: false, fewshot: false}` et `# sft: {hf: models/sft_<base>/adapter, dtype: bfloat16, load_in_4bit: false, fewshot: false}`.
- [ ] **Étape 2 : `cmd_gen`.**
  - `fewshot = spec.get("fewshot", True)`, `n = variant.get("n", 1)`.
  - Si `n > 1` :
    - charger `load_embedder(cfg["select_embedder"]["name"])` ;
    - poser `tok.pad_token = tok.pad_token or tok.eos_token` ;
    - générer `n` candidats ;
    - `best = best_of_n(candidate_rows(item, cands, model, tok, sel, floor=cfg["select_embedder"]["floor"]), strict=use_mask is not None)` ;
    - renvoyer `{"text": best["output"], "truncated": best["degenerate"] == "truncated"}`.
  - Sinon, le comportement actuel.
  - Passer `no_repeat_output=variant.get("no_repeat_output", 0)` et `fewshot=fewshot` à `generate`.
  - `meta` gagne `n`, `num_beams`, `no_repeat_output`, `fewshot` et `select_embedder` (nom, ou `None` si `n == 1`).
- [ ] **Étape 3 :** `pytest -q`. Attendu : tout est vert (`test_bench.py` lit `bench.yaml` indirectement).
- [ ] **Étape 4 : smoke test sur CPU.**
  - `python scripts/bench.py gen --model qwen3-0.6b --variant masque-best16 --limit 1`, puis `--variant masque-beam20 --limit 1`.
  - Attendu : 1 sortie lipogramme par fichier, et un `meta.json` avec `n` = 16 ou `num_beams` = 20.
  - Si la mémoire manque avec 3 Go libres : noter l'échec, s'appuyer sur les tests de la tâche 6, et laisser la vérification au contrôle préalable du PC GPU (`gen --limit 1`).
- [ ] **Étape 5 :** supprimer les fichiers du smoke test : `bench/outputs/qwen3-0.6b__*`. Ils seraient sinon notés dans le vrai tableau.
- [ ] **Étape 6 :** commiter.

```bash
git add configs/bench.yaml scripts/bench.py
git commit -m "bench: variantes masque-best16, masque-beam20(-best16), clé fewshot, modèles locaux en bf16"
```

### Task 8 : vérification de bout en bout, analyse et documentation

**Fichiers :**
- Créer : `docs/gatsby_pistes.md`
- Modifier : `docs/decisions.md`, `bench/README.md`, `bench/prompts/gpu-local.md`

- [ ] **Étape 1 : chaîne complète sur CPU.** Avec les fichiers `original__copie` et `e-delete__suppression` de la tâche 2 présents, lancer `python scripts/bench.py score --ref Qwen/Qwen3-0.6B`, puis `python scripts/bench.py table`.
  - Attendu dans `bench/table.md` : la colonne `gm_100w_mean` ; les intervalles sur `success_rate` et `sem_sim_mean` ; `original / copie` avec `sem_sim` 1, `oov_rate` 0 et `success_rate` 0 ; une ligne `e-delete / suppression`.
  - **Noter** pour l'analyse : `success_rate`, `sem_sim_mean`, `oov_rate_mean` et `gm_100w_mean` de ces deux lignes. Ces valeurs ne dépendent pas de la référence de fluency ; la `fluency` du smoke test ne compte pas, puisqu'elle est calculée sous Qwen.
- [ ] **Étape 2 :** supprimer `bench/scores/` et `bench/table.md`, qui n'existaient pas avant et contiennent des scores calculés avec une référence de test.
- [ ] **Étape 3 : écrire `docs/gatsby_pistes.md`** (spec, section « 2. », et annexe) :
  1. glossaire, nos variables et les leurs (tableaux de l'annexe) ;
  2. leurs choix face aux nôtres, point par point, avec l'explication de la décision 6 ;
  3. pistes retenues A, B, C, D, H : lesquelles visent la mesure, lesquelles les résultats, avec les **chiffres de l'étape 1** pour E-Delete et la part de mots avec un caractère interdit (tâche 2) face aux 37,54 % de l'article ;
  4. pistes écartées et leurs raisons, dont G par choix de l'utilisateur ;
  5. conséquences des 20 Go ;
  6. protocole d'ablation : `<base>`, `<base>-zs` et `sft` × 6 variantes, et comment lire le tableau ;
  7. paragraphe d'état de l'art corrigé, prêt à coller, puis les corrections suggérées pour le rendu.
- [ ] **Étape 4 : `docs/decisions.md`.** Ajouter une section « 2026-12-04 — Pistes tirées de Gatsby » et la décision 25, avec le contenu de la spec, section « 9. » : 20 Go → bf16 ; réglages de A, B, C, D, H ; catégories LanguageTool exclues (tâche 4) ; plancher MiniLM (tâche 5) ; G écarté ; sources non régénérées ; ajout à la décision 6 sur `no_repeat_output`. Préciser aussi que la ligne « base sans exemples » est un choix de l'utilisateur.
- [ ] **Étape 5 : `bench/README.md` et `bench/prompts/gpu-local.md`.**
  - Retirer `bitsandbytes` de l'installation et remplacer les mentions de 8 Go et de 4-bit par 20 Go et bf16.
  - Ajouter : Java ≥ 17 pour `score` (LanguageTool, environ 250 Mo téléchargés au premier lancement) ; l'étape `python scripts/bench.py baselines` avant `score` ; les 3 nouvelles variantes, avec la règle « obligatoires sur la base choisie, `<base>-zs` et `sft` ; facultatives sur les autres » ; le repli en cas de manque de mémoire (16 puis 12 faisceaux, ou candidats en 2 × 8, valeur réelle notée dans `meta`).
- [ ] **Étape 6 :** `pytest -q`. Attendu : tout est vert. `git status --short` ne montre que les fichiers de cette tâche et le travail non suivi de l'utilisateur.
- [ ] **Étape 7 :** commiter.

```bash
git add docs/gatsby_pistes.md docs/decisions.md bench/README.md bench/prompts/gpu-local.md
git commit -m "docs: analyse des pistes Gatsby, décision 25, guide du benchmark mis à jour"
```
