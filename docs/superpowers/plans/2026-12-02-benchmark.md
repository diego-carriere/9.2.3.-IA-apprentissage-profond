# Benchmark sans fine-tuning : plan d'implémentation

> **Pour les agents :** sous-skill REQUIS : superpowers:subagent-driven-development (recommandé) ou superpowers:executing-plans, tâche par tâche. Les étapes utilisent des cases à cocher (`- [ ]`).

**But :** noter 4 modèles locaux (3 variantes chacun) et 3 modèles frontière (zero-shot / few-shot) sur 100 textes figés, avec un seul calcul de scores, et produire `bench/table.md`.

**Architecture :** la logique testable vit dans `src/lipogram/bench.py` (tirage des 100, lots, messages, lecture des réponses, reprise de génération, scores, tableau). `scripts/bench.py` est une CLI mince à sous-commandes qui charge les modèles et appelle cette logique, comme `scripts/build_data.py` avec `lipogram.data_build`. Toutes les sorties passent par le même format, `bench/outputs/<modèle>__<variante>.jsonl`.

**Stack :** Python ≥ 3.12, PyTorch, transformers 5.23, sentence-transformers 6.3, PyYAML, pytest. Aucune nouvelle dépendance.

**Spec :** `docs/superpowers/specs/2026-12-02-benchmark-design.md`

## Contraintes globales

- Pas de ligne `Co-Authored-By: Claude …` dans les commits (CLAUDE.md).
- Ne jamais modifier ni commiter le travail en cours de l'utilisateur. Ne commiter que les fichiers nommés dans chaque tâche.
- Pas de nouvelle dépendance ; on réutilise les modules `lipogram.*`.
- Clés des modèles locaux : `mistral-7b`, `llama-3.1-8b`, `gemma-4-e4b`, `qwen-3.5-4b`, plus `qwen3-0.6b` (smoke test sur CPU uniquement).
- Clés des modèles frontière : `opus-5.5`, `gpt-6.1-sol`, `gemini-3.1-pro`.
- Variantes : `prompt`, `masque`, `masque-beam`. Protocoles : `zero-shot`, `few-shot`.
- Nom d'un fichier de sorties : `<modèle>__<variante ou protocole>.jsonl`.
- Graine du tirage des 100 : `20261202`. Graine de génération : `seed` (0) + position du texte dans `bench100.jsonl`.
- Génération : T = 0,7, top_p = 0,9, `max_new_tokens` = 384, `repetition_penalty` = 1,0, `no_repeat_ngram_size` = 0. Beam search : 4 faisceaux, sans échantillonnage.
- Référence `fluency` : `croissantllm/CroissantLLMBase`. Seuil de succès : `filter.min_sem_sim` de `configs/data.yaml` (0,25).
- Claude : `--model opus --effort high`, prompt système `"Tu es un assistant."`, timeout 5400 s.

## Points de vigilance

1. **Relance d'un lot incomplet** : le message de relance garde les numéros d'origine (« 3 », « 7 »), sinon la réponse `_b` serait rattachée aux mauvais textes. → test `test_reask_keeps_original_keys` (tâche 3).
2. **Réponse de chat qui n'est pas du JSON** (refus, réponse coupée, « continuer ? ») : le lot entier est compté comme manquant, sans plantage. → `test_kit_parse_round_trip` (tâche 3).
3. **Génération tuée en pleine écriture** : une dernière ligne JSON incomplète ne doit ni planter la reprise, ni être recollée à la suivante. → `test_run_gen_resumes_and_repairs_partial_line` (tâche 5).
4. **Fichier de sorties avec des id inconnus** (mauvais rattachement lot → texte) : le calcul des scores refuse au lieu de noter n'importe quoi. → `test_score_rejects_unknown_ids` (tâche 6).
5. **Paragraphes de dialogue contenant des retours à la ligne** : aller-retour exact kit → réponse → sortie. → `test_kit_parse_round_trip` (tâche 3).

---

### Task 0: prérequis, le travail en cours est commité

- [ ] **Étape 1 :** lancer `git status --short`. Si `src/lipogram/data_build.py`, `src/lipogram/metrics.py`, `docs/decisions.md`, `configs/lexicon_extra.txt`, `scripts/build_data.py` ou les tests apparaissent modifiés, **s'arrêter** et demander à l'utilisateur de les commiter : `metrics.py` (Lexique) change `oov_rate`, et la tâche 7 ajoute la décision 22 dans `decisions.md`. Ne rien commiter à sa place.
- [ ] **Étape 2 :** `source ../.venv/bin/activate && pytest -q`. Attendu : tous les tests verts, ce qui fixe la base avant tout changement.

### Task 1: beam search dans `generate()` et fin de tour de Llama 3.1

**Fichiers :**
- Modifier : `src/lipogram/generate.py` (`generate`)
- Modifier : `src/lipogram/token_mask.py` (`END_TOKENS`, ligne 24)
- Tests : `tests/test_generate.py`, `tests/test_token_mask.py`

**Interfaces :**
- Produit : `generate(model, tok, source, mask, n=1, temperature=0.7, top_p=0.9, max_new_tokens=256, repetition_penalty=1.0, no_repeat_ngram_size=0, seed=0, fewshot=True, num_beams=1) -> list[dict]` (dicts `{"text", "truncated"}`, inchangés).

- [ ] **Étape 1 : écrire les tests qui échouent**

```python
# tests/test_generate.py
@pytest.mark.slow
def test_random_model_masked_beam_is_lipogram(tiny):
    model, tok, mask = tiny
    out = generate(model, tok, "Le soleil se lève sur la mer.", mask, n=1, num_beams=4)
    assert len(out) == 1 and is_lipogram(out[0]["text"]) and isinstance(out[0]["truncated"], bool)

# tests/test_token_mask.py
def test_eot_id_is_allowed_end_token():
    from types import SimpleNamespace as NS
    tok = NS(eos_token_id=0, added_tokens_decoder={7: NS(content="<|eot_id|>"), 8: NS(content="<|eom_id|>")})
    assert default_allowed_special(tok) == {0, 7}
```

- [ ] **Étape 2 :** `pytest tests/test_generate.py::test_random_model_masked_beam_is_lipogram tests/test_token_mask.py::test_eot_id_is_allowed_end_token -v`. Attendu : 2 échecs (argument `num_beams` inconnu ; `7` absent).
- [ ] **Étape 3 : implémenter.**
  - Ajouter `num_beams: int = 1` à `generate`. Si `num_beams > 1` : `do_sample=False`, `num_beams=num_beams`, `num_return_sequences=n`, avec `assert n <= num_beams`, et **ne pas** passer `temperature` ni `top_p` (transformers prévient s'ils accompagnent un décodage sans échantillonnage). Sinon, l'appel actuel ne change pas.
  - Ajouter `"<|eot_id|>"` à `END_TOKENS`. Pas de hausse de `MASK_VERSION` : ce token n'existe dans aucun tokenizer dont le masque est déjà en cache (Qwen).
- [ ] **Étape 4 :** relancer la commande de l'étape 2, puis `pytest -q`. Attendu : tout passe.
- [ ] **Étape 5 : commit**

```bash
git add src/lipogram/generate.py src/lipogram/token_mask.py tests/test_generate.py tests/test_token_mask.py
git commit -m "generate: constrained beam search option; allow Llama 3.1 end-of-turn token"
```

### Task 2: le jeu figé de 100 textes

**Fichiers :**
- Créer : `src/lipogram/bench.py`, `scripts/bench.py`, `data/eval/bench100.jsonl` (produit par la CLI)
- Test : `tests/test_bench.py`

**Interfaces :**
- Produit :
  - dans `lipogram.bench` : `ROOT: Path`, `BENCH_FILE = ROOT / "data/eval/bench100.jsonl"`, `BENCH_SEED = 20261202` ;
  - `eval_rows() -> list[dict]` : les 280 lignes de `data/eval/{phrases,paragraphes,pieges}.jsonl`, dans cet ordre ;
  - `select_bench(rows: list[dict], seed: int = BENCH_SEED) -> list[dict]` ;
  - `load_bench(path: Path = BENCH_FILE) -> list[dict]`.
  - CLI : `python scripts/bench.py subset` (argparse avec sous-commandes ; chemin `src` ajouté à `sys.path` comme dans `scripts/eval.py`).

- [ ] **Étape 1 : écrire le test qui échoue**

```python
# tests/test_bench.py
from collections import Counter
from lipogram import bench

def test_select_bench_is_stratified_and_deterministic():
    rows = bench.eval_rows()
    sel = bench.select_bench(rows)
    assert sel == bench.select_bench(rows) and len(sel) == 100 and len({r["id"] for r in sel}) == 100
    kinds = Counter(r["kind"] for r in sel)
    assert kinds == {"phrases": 60, "paragraphes": 25, "pieges": 15}
    assert set(Counter(r["genre"] for r in sel if r["kind"] == "phrases").values()) == {12}
    assert set(Counter(r["genre"] for r in sel if r["kind"] == "paragraphes").values()) == {5}
    assert all(r in rows for r in sel)                               # identical to the frozen rows
    assert [r["kind"] for r in sel] == sorted((r["kind"] for r in sel), key=["phrases", "paragraphes", "pieges"].index)
```

- [ ] **Étape 2 :** `pytest tests/test_bench.py -v`. Attendu : échec, `lipogram.bench` n'existe pas encore.
- [ ] **Étape 3 : implémenter `eval_rows`, `select_bench`, `load_bench`.**
  - Un seul `random.Random(seed)`.
  - Phrases : pour chaque genre trié, `rng.sample` de 12 sur 40. Paragraphes : 5 sur 10 par genre trié. Pièges : `rng.sample` de 15 sur 30.
  - Sortie dans l'ordre phrases, paragraphes, pièges, chaque groupe trié par id.
  - Sous-commande `subset` : écrit `BENCH_FILE` (une ligne `json.dumps(r, ensure_ascii=False)` par texte) et affiche son sha256.
- [ ] **Étape 4 :** `pytest tests/test_bench.py -v` passe. Puis lancer `python scripts/bench.py subset` et noter le sha256 affiché.
- [ ] **Étape 5 : figer le fichier par un test**

```python
import hashlib
BENCH_SHA256 = "<sha256 affiché à l'étape 4>"

def test_bench_file_is_frozen():
    assert hashlib.sha256(bench.BENCH_FILE.read_bytes()).hexdigest() == BENCH_SHA256
    assert bench.load_bench() == bench.select_bench(bench.eval_rows())
```

  Lancer `pytest tests/test_bench.py -v`. Attendu : PASS.
- [ ] **Étape 6 : commit**

```bash
git add src/lipogram/bench.py scripts/bench.py data/eval/bench100.jsonl tests/test_bench.py
git commit -m "bench: frozen 100-text subset of the eval set"
```

### Task 3: messages à coller (kit) et lecture des réponses (parse)

**Fichiers :**
- Modifier : `src/lipogram/bench.py`, `scripts/bench.py`
- Créer : `bench/kit/{zero-shot,few-shot}/lot_01.txt` … `lot_10.txt` (produits par la CLI)
- Test : `tests/test_bench.py`

**Interfaces :**
- Consomme : `load_bench()` (tâche 2) ; `lipogram.data_build.parse_json_object(text, keys) -> dict[str, str]` et `MalformedAnswer`.
- Produit :
  - `PROTOCOLS = ("zero-shot", "few-shot")`, `N_LOTS = 10` ;
  - `lots(items: list[dict]) -> list[list[dict]]` : le texte i va dans le lot `i % 10`, l'ordre est conservé. Dans un lot, les clés sont `"1"`…`"10"` dans cet ordre ;
  - `lot_message(protocol: str, texts: dict[str, str]) -> str` ;
  - `write_kit(items: list[dict], kit_dir: Path) -> None` ;
  - `parse_protocol(reply_dir: Path, items: list[dict]) -> tuple[dict[str, str], dict[int, list[str]]]` : (id → sortie trouvée, numéro de lot 1–10 → clés manquantes). Un lot complet n'apparaît pas dans le second dict.
  - CLI : `kit` et `parse --model <clé>`.

Texte exact de `lot_message`. `RULES` est `prompts/system.txt` sans la phrase `Tu réponds uniquement par le texte réécrit, sans commentaire ni guillemets ajoutés.`, avec un `assert` qui vérifie que cette phrase est bien présente avant de la retirer. Le bloc « Exemples » n'apparaît qu'en few-shot, au même format que `teacher_system()` :

```
{RULES}

Exemples :
- {source}
  → {target}
…

Tu reçois un objet JSON {"1": texte, "2": texte, ...}. Réponds UNIQUEMENT par un objet JSON avec les mêmes clés, chaque valeur étant la réécriture du texte correspondant. Aucun autre texte.

{json.dumps(texts, ensure_ascii=False, indent=1)}
```

- [ ] **Étape 1 : écrire les tests qui échouent**

```python
import json

def _payload(msg):  # the JSON object is the message's last block
    return json.loads(msg[msg.rindex("\n\n{") + 2:])

def test_lots_mix_kinds():
    ls = bench.lots(bench.load_bench())
    assert len(ls) == 10 and all(len(l) == 10 for l in ls)
    assert [Counter(r["kind"] for r in l) for l in ls[:5]] == [{"phrases": 6, "paragraphes": 3, "pieges": 1}] * 5
    assert [Counter(r["kind"] for r in l) for l in ls[5:]] == [{"phrases": 6, "paragraphes": 2, "pieges": 2}] * 5

def test_lot_message_protocols():
    texts = {"1": "Le chat.", "2": "Ligne un\nLigne deux"}
    zero, few = bench.lot_message("zero-shot", texts), bench.lot_message("few-shot", texts)
    assert "Exemples :" not in zero and "Exemples :" in few
    assert "Tu réponds uniquement par le texte réécrit" not in zero
    assert _payload(zero) == texts and _payload(few) == texts
    with pytest.raises(ValueError):
        bench.lot_message("one-shot", texts)

def test_reask_keeps_original_keys():
    assert list(_payload(bench.lot_message("zero-shot", {"3": "a", "7": "b"}))) == ["3", "7"]

def test_kit_parse_round_trip(tmp_path):
    items = bench.load_bench()
    bench.write_kit(items, tmp_path / "kit")
    assert len(list((tmp_path / "kit" / "few-shot").glob("lot_*.txt"))) == 10
    ls, rd = bench.lots(items), tmp_path / "replies"
    rd.mkdir()
    ans = lambda lot, keys: {k: f"sortie {lot[int(k) - 1]['id']}\nsuite" for k in keys}
    all_keys = [str(k) for k in range(1, 11)]
    (rd / "lot_01.txt").write_text("```json\n" + json.dumps(ans(ls[0], all_keys), ensure_ascii=False) + "\n```")
    (rd / "lot_02.txt").write_text(json.dumps(ans(ls[1], [k for k in all_keys if k not in ("3", "7")])))
    (rd / "lot_02_b.txt").write_text("Voici :\n" + json.dumps(ans(ls[1], ["3", "7"])))
    (rd / "lot_03.txt").write_text("Désolé, je ne peux pas répondre.")
    outputs, missing = bench.parse_protocol(rd, items)
    assert len(outputs) == 20 and outputs[ls[1][2]["id"]] == f"sortie {ls[1][2]['id']}\nsuite"
    assert 1 not in missing and 2 not in missing and missing[3] == all_keys and set(missing) == set(range(3, 11))
```

- [ ] **Étape 2 :** `pytest tests/test_bench.py -v`. Attendu : les 4 nouveaux tests échouent (fonctions absentes).
- [ ] **Étape 3 : implémenter.**
  - `parse_protocol` lit, pour le lot k, les fichiers `lot_{k:02d}*.txt` triés par nom. Pour chaque clé, la première réponse valide l'emporte. Un `MalformedAnswer` signifie que ce fichier n'apporte rien : on affiche un avertissement sur stderr.
  - Sous-commande `kit` : `write_kit(load_bench(), ROOT / "bench/kit")`.
  - Sous-commande `parse --model <clé>` : pour chaque protocole dont `bench/replies/<clé>/<protocole>/` existe, elle :
    - écrit `bench/outputs/<clé>__<protocole>.jsonl` (lignes `{"id", "output"}`, seulement les sorties trouvées) ;
    - pour chaque lot incomplet, écrit `relance_lot_XX.txt` (`lot_message` sur les seules clés manquantes) dans le même dossier ;
    - affiche « lot XX : manque 3, 7 → relance_lot_XX.txt ».
- [ ] **Étape 4 :** `pytest tests/test_bench.py -v` passe. Puis `python scripts/bench.py kit` : on obtient 20 fichiers, et `bench/kit/few-shot/lot_01.txt` se lit correctement.
- [ ] **Étape 5 : commit**

```bash
git add src/lipogram/bench.py scripts/bench.py tests/test_bench.py bench/kit
git commit -m "bench: paste-ready lot messages and reply parser for frontier models"
```

### Task 4: envoi des lots à Claude Opus

**Fichiers :**
- Modifier : `src/lipogram/bench.py`, `scripts/bench.py`
- Test : `tests/test_bench.py`

**Interfaces :**
- Consomme : `lots`, `lot_message` (tâche 3) ; `lipogram.data_build.claude_cli(system, prompt, model, effort="low", timeout=900) -> dict`.
- Produit :
  - `CLAUDE_SYSTEM = "Tu es un assistant."` ;
  - `run_claude(items: list[dict], protocol: str, reply_dir: Path, runner: Callable, lot_numbers: list[int] | None = None, model: str = "opus", effort: str = "high") -> int` : renvoie le nombre de nouveaux appels.
  - CLI : `claude --protocol <zero-shot|few-shot> [--lots 1 2 …]`, avec `runner=functools.partial(claude_cli, timeout=5400)` et `reply_dir = bench/replies/opus-5.5/<protocole>`.

- [ ] **Étape 1 : écrire le test qui échoue**

```python
def test_run_claude_writes_replies_and_caches(tmp_path):
    items, calls = bench.load_bench(), []
    def runner(system, prompt, model, effort):
        calls.append((system, prompt, model, effort))
        return {"result": '{"1": "x"}', "total_cost_usd": 0.5, "modelUsage": {"claude-opus-5-5": {}}}
    assert bench.run_claude(items, "few-shot", tmp_path, runner, lot_numbers=[1]) == 1
    texts = {str(i + 1): r["text"] for i, r in enumerate(bench.lots(items)[0])}
    assert calls == [(bench.CLAUDE_SYSTEM, bench.lot_message("few-shot", texts), "opus", "high")]
    assert (tmp_path / "lot_01.txt").read_text() == '{"1": "x"}'
    log = [json.loads(l) for l in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert log[0]["lot"] == 1 and log[0]["total_cost_usd"] == 0.5 and "modelUsage" in log[0]
    assert bench.run_claude(items, "few-shot", tmp_path, runner, lot_numbers=[1]) == 0   # cached
```

- [ ] **Étape 2 :** `pytest tests/test_bench.py::test_run_claude_writes_replies_and_caches -v`. Attendu : échec, la fonction n'existe pas.
- [ ] **Étape 3 : implémenter `run_claude`.**
  - On saute un lot dont `lot_XX.txt` existe déjà. Sinon, on écrit `out["result"]` dans ce fichier.
  - On ajoute une ligne à `calls.jsonl` : `lot`, `protocol`, `model`, `effort`, ainsi que `total_cost_usd`, `duration_ms`, `usage` et `modelUsage` s'ils sont présents dans `out`.
  - Une `TeacherError` remonte telle quelle : le lot reste à faire.
- [ ] **Étape 4 :** `pytest tests/test_bench.py -v` passe.
- [ ] **Étape 5 : commit**

```bash
git add src/lipogram/bench.py scripts/bench.py tests/test_bench.py
git commit -m "bench: send lots to Claude Opus via claude -p, one cached reply per lot"
```

### Task 5: génération des modèles locaux

**Fichiers :**
- Créer : `configs/bench.yaml`
- Modifier : `src/lipogram/bench.py`, `scripts/bench.py`
- Test : `tests/test_bench.py`

**Interfaces :**
- Consomme : `generate(..., num_beams)` (tâche 1), `lipogram.generate.load(name, dtype, load_in_4bit) -> (model, tok, mask)`, `load_bench()`.
- Produit :
  - `run_gen(items: list[dict], out_path: Path, gen_one: Callable[[int, dict], dict], limit: int | None = None) -> list[float]` : `gen_one(position, item)` renvoie `{"text", "truncated"}`. On ajoute la ligne `{"id", "output", "truncated"}` puis on flush. La fonction renvoie les secondes par texte nouvellement généré.
  - CLI : `gen --model <clé> --variant <variante> [--limit N]`. Elle écrit `bench/outputs/<clé>__<variante>.jsonl` et `.meta.json` avec les clés `hf`, `variant`, `sec_per_text` (moyenne de cette exécution, `null` si rien de nouveau), `peak_vram_gb` (`null` sans CUDA), `mask_forbidden_frac` (`mask.float().mean().item()`), `date` (ISO) et `n_done`.

Contenu de `configs/bench.yaml` :

```yaml
seed: 0
local_models:
  mistral-7b: {hf: mistralai/Mistral-7B-Instruct-v0.3, dtype: bfloat16, load_in_4bit: true}
  llama-3.1-8b: {hf: meta-llama/Llama-3.1-8B-Instruct, dtype: bfloat16, load_in_4bit: true}   # licence à accepter sur HF
  gemma-4-e4b: {hf: google/gemma-4-E4B-it, dtype: bfloat16, load_in_4bit: true}
  qwen-3.5-4b: {hf: Qwen/Qwen3.5-4B, dtype: bfloat16, load_in_4bit: true}
  qwen3-0.6b: {hf: Qwen/Qwen3-0.6B, dtype: bfloat16, load_in_4bit: false}                    # smoke CPU uniquement
variants:
  prompt: {mask: false, num_beams: 1}
  masque: {mask: true, num_beams: 1}
  masque-beam: {mask: true, num_beams: 4}
generation: {temperature: 0.7, top_p: 0.9, max_new_tokens: 384, repetition_penalty: 1.0, no_repeat_ngram_size: 0}
frontier_models: [opus-5.5, gpt-6.1-sol, gemini-3.1-pro]
reference_lm: croissantllm/CroissantLLMBase
```

- [ ] **Étape 1 : écrire les tests qui échouent**

```python
def test_run_gen_resumes_and_repairs_partial_line(tmp_path):
    items, out, seen = bench.load_bench()[:3], tmp_path / "o.jsonl", []
    out.write_text(json.dumps({"id": items[0]["id"], "output": "a", "truncated": False}) + '\n{"id": "phra')
    def gen_one(i, item):
        seen.append(i)
        return {"text": f"t{i}", "truncated": False}
    assert len(bench.run_gen(items, out, gen_one)) == 2 and seen == [1, 2]
    assert [json.loads(l)["id"] for l in out.read_text().splitlines()] == [r["id"] for r in items]

def test_run_gen_limit(tmp_path):
    items, seen = bench.load_bench(), []
    bench.run_gen(items, tmp_path / "o.jsonl", lambda i, it: seen.append(i) or {"text": "x", "truncated": False}, limit=3)
    assert seen == [0, 1, 2]
```

- [ ] **Étape 2 :** `pytest tests/test_bench.py -v -k run_gen`. Attendu : 2 échecs.
- [ ] **Étape 3 : implémenter `run_gen`.**
  - Au démarrage, on tronque le fichier après sa dernière ligne JSON valide.
  - On ne traite que les `items[:limit]` dont l'id n'est pas encore écrit, en passant leur position dans `items` (la graine reste ainsi stable d'une reprise à l'autre).
  - On écrit `configs/bench.yaml` et la sous-commande `gen`. Celle-ci appelle `generate(model, tok, item["text"], mask if variant["mask"] else None, n=1, num_beams=variant["num_beams"], seed=cfg["seed"] + i, **cfg["generation"])[0]` et affiche la progression comme `scripts/eval.py`.
- [ ] **Étape 4 :** `pytest tests/test_bench.py -v` passe.
- [ ] **Étape 5 : vérifier les identifiants HF.**

  Lancer `python -c "from huggingface_hub import HfApi; [print(m, HfApi().model_info(m).id) for m in ['mistralai/Mistral-7B-Instruct-v0.3','meta-llama/Llama-3.1-8B-Instruct','google/gemma-4-E4B-it','Qwen/Qwen3.5-4B','croissantllm/CroissantLLMBase']]"`. Attendu : 5 lignes sans erreur. Pour un identifiant introuvable, chercher le bon (`HfApi().list_models(search="gemma-4")`, version instruct) et corriger `configs/bench.yaml`.
- [ ] **Étape 6 : smoke test sur CPU.**

  Lancer `python scripts/bench.py gen --model qwen3-0.6b --variant masque --limit 3`, puis la même commande avec `--variant masque-beam`.

  Attendu :
  - 3 lignes dans chaque `bench/outputs/qwen3-0.6b__*.jsonl`, toutes des lipogrammes, ce que confirme `python -c "import json,sys; sys.path.insert(0,'src'); from lipogram.rules import is_lipogram; print(all(is_lipogram(json.loads(l)['output']) for f in ['masque','masque-beam'] for l in open(f'bench/outputs/qwen3-0.6b__{f}.jsonl')))"` (doit afficher `True`) ;
  - un `.meta.json` rempli.
- [ ] **Étape 7 : commit** (sans les sorties du smoke test)

```bash
git add configs/bench.yaml src/lipogram/bench.py scripts/bench.py tests/test_bench.py
git commit -m "bench: resumable local generation (prompt / mask / mask + beam) with run metadata"
```

### Task 6: calcul des scores et tableau

**Fichiers :**
- Modifier : `src/lipogram/bench.py`, `scripts/bench.py`
- Test : `tests/test_bench.py`

**Interfaces :**
- Consomme : `lipogram.metrics.score_rows`, `degenerate_reason`, `oov_rate`, `len_ratio`, `sem_sim`, `fluency`, `load_embedder`, `EMBEDDER` ; `lipogram.rules.is_lipogram`.
- Produit :
  - `score_items(items: list[dict], outputs: dict[str, dict], sim_fn: Callable[[list[str], list[str]], list[float]], flu_fn: Callable[[list[str]], list[float]]) -> list[dict]` :
    - `outputs` associe chaque id à la ligne du fichier de sorties (`output`, et `truncated` s'il existe). On lève une `ValueError` si un id ne fait pas partie de `items`.
    - On renvoie une ligne par texte de `items` avec les clés `id`, `kind`, `source`, `output`, `lipogram`, `sem_sim`, `fluency`, `oov_rate`, `len_ratio`, `degenerate`.
    - Une sortie absente ou vide (après `strip`) donne : `output=""`, `lipogram=False`, `sem_sim=0.0`, `fluency=nan`, `degenerate="missing"` ou `"empty"`.
  - `aggregate(rows: list[dict], min_sem_sim: float) -> dict` : `score_rows(rows)`, avec `lipogram_rate` remplacé par la moyenne de `r["lipogram"]`, plus `success_rate`, la moyenne de (`lipogram` ∧ `degenerate is None` ∧ `sem_sim ≥ min_sem_sim`).
  - `render_table(scores: dict[str, dict], metas: dict[str, dict], appendix: str = "") -> str` :
    - `scores[nom] = {"ref", "overall", "by_kind"}`.
    - Une ligne `Référence fluency : <ref>`, puis 3 tableaux markdown triés par nom :
      1. une ligne `modèle / variante`, avec les colonnes `success_rate`, `lipogram_rate`, `sem_sim_mean`, `fluency_mean`, `oov_rate_mean`, `len_in_range`, `degenerate_rate` ;
      2. `lipogram_rate` et `sem_sim_mean` pour phrases, paragraphes et pièges ;
      3. les seuls noms présents dans `metas`, avec `% vocab interdit`, `s/texte` et `VRAM max (Go)`.
    - Puis `appendix`. Une valeur NaN ou `None` s'affiche `—`, les autres avec 3 décimales.
  - CLI :
    - `score [--ref <modèle>]` : référence par défaut `reference_lm`. Écrit `bench/scores/<nom>.jsonl` (les lignes) et `<nom>.json` (`ref`, `overall`, `by_kind`) pour chaque `bench/outputs/*.jsonl` ;
    - `table` : écrit `bench/table.md` à partir de `bench/scores/*.json`, `bench/outputs/*.meta.json` et `bench/gatsby_reference.md` s'il existe.

- [ ] **Étape 1 : écrire les tests qui échouent**

```python
import math

def test_score_counts_missing_and_empty_as_failure():
    items = bench.load_bench()[:3]
    outs = {items[0]["id"]: {"output": "Un chat dort sur un divan."}, items[1]["id"]: {"output": "  "}}
    rows = bench.score_items(items, outs, lambda s, o: [0.9] * len(o), lambda t: [-2.0] * len(t))
    assert [r["lipogram"] for r in rows] == [True, False, False]
    assert [r["degenerate"] for r in rows][1:] == ["empty", "missing"] and rows[2]["sem_sim"] == 0.0
    agg = bench.aggregate(rows, 0.25)
    assert agg["lipogram_rate"] == agg["success_rate"] == 1 / 3

def test_score_rejects_unknown_ids():
    with pytest.raises(ValueError):
        bench.score_items(bench.load_bench()[:3], {"nope": {"output": "x"}}, lambda s, o: [], lambda t: [])

def test_render_table_has_three_tables_and_appendix():
    agg = {"success_rate": 0.5, "lipogram_rate": 1.0, "sem_sim_mean": 0.4, "fluency_mean": float("nan"),
           "oov_rate_mean": 0.01, "len_in_range": 0.9, "degenerate_rate": 0.0}
    sc = {"ref": "croissantllm/CroissantLLMBase", "overall": agg, "by_kind": {k: agg for k in ("phrases", "paragraphes", "pieges")}}
    md = bench.render_table({"mistral-7b__masque": sc, "opus-5.5__few-shot": sc},
                            {"mistral-7b__masque": {"mask_forbidden_frac": 0.3, "sec_per_text": 4.2, "peak_vram_gb": None}},
                            appendix="## Gatsby")
    assert "mistral-7b / masque" in md and "opus-5.5 / few-shot" in md and "—" in md
    assert md.count("| opus-5.5 / few-shot |") == 2                    # tables 1 and 2, not the local-only table 3
    assert md.rstrip().endswith("## Gatsby") and "croissantllm/CroissantLLMBase" in md
```

- [ ] **Étape 2 :** `pytest tests/test_bench.py -v -k "score or render"`. Attendu : 3 échecs.
- [ ] **Étape 3 : implémenter `score_items`, `aggregate`, `render_table`, puis les sous-commandes `score` et `table`.**
  - Dans `score`, `sim_fn` vaut `lambda s, o: sem_sim(s, o, embedder)` et `flu_fn` vaut `lambda t: fluency(t, ref_model, ref_tok)`.
  - La référence est chargée par `AutoTokenizer` et `AutoModelForCausalLM` (bf16, `device_map={"": 0}` si CUDA), avec `tok.pad_token = tok.pad_token or tok.eos_token`. On n'utilise pas `generate.load`, qui construirait un masque inutile.
  - `min_sem_sim` se lit dans `configs/data.yaml` → `filter.min_sem_sim`.
- [ ] **Étape 4 :** `pytest tests/test_bench.py -v` passe.
- [ ] **Étape 5 : smoke test.** Lancer `python scripts/bench.py score --ref Qwen/Qwen3-0.6B && python scripts/bench.py table`. Attendu : `bench/table.md` contient les 2 lignes `qwen3-0.6b / masque` et `qwen3-0.6b / masque-beam`, avec `lipogram_rate` = 1.000 pour 3 textes notés sur 100 (`success_rate` ≤ 0,03, puisque 97 sorties manquent). Vérifier ensuite que la référence par défaut se charge : `python scripts/bench.py score`. Si la RAM de ce PC ne suffit pas pour CroissantLLM (1,3 B en bf16), le noter pour le PC GPU, sans changer de référence.
- [ ] **Étape 6 : supprimer les artefacts du smoke test** (`bench/outputs/qwen3-0.6b__*`, `bench/scores/`, `bench/table.md`), puis commit :

```bash
git add src/lipogram/bench.py scripts/bench.py tests/test_bench.py
git commit -m "bench: shared scoring (fixed fluency reference, success_rate) and markdown table"
```

### Task 7: guide, référence Gatsby, décision 24

**Fichiers :**
- Créer : `bench/README.md`, `bench/gatsby_reference.md`
- Modifier : `docs/decisions.md` (ajouter à la fin)

- [ ] **Étape 1 : `bench/gatsby_reference.md`.**
  - Recopier exactement le tableau 2 de https://arxiv.org/html/2505.20501v2 : méthodes, CS, OOV, RD, GM, % de « e ». Le relire chiffre par chiffre sur la page.
  - Titre « Référence publiée : Gatsby without the 'E' (anglais, non comparable) ».
  - Ajouter les mises en garde de la spec : anglais / *The Great Gatsby* ; CS = cosinus MiniLM non recentré, OOV et GM via LanguageTool ; GPT-4o à 5,94 % de « e » malgré « 100 % de respect » ; sens de RD non précisé ; aucun code publié.
- [ ] **Étape 2 : `bench/README.md`**, en trois sections.
  - **GPT et Gemini (chat web) :**
    - pour chaque fichier `bench/kit/<protocole>/lot_XX.txt`, ouvrir une **nouvelle conversation**, choisir le mode de réflexion le plus élevé disponible, coller le message entier ;
    - coller la réponse brute dans `bench/replies/<clé>/<protocole>/lot_XX.txt` ;
    - remplir `bench/replies/<clé>/NOTES.md` : nom exact du modèle affiché, mode de réflexion, type de compte, dates ;
    - lancer `python scripts/bench.py parse --model <clé>`. Pour chaque `relance_lot_XX.txt`, envoyer la relance dans la même conversation et coller la réponse dans `lot_XX_b.txt` ;
    - ne jamais retoucher une réponse.
  - **Claude :**
    - lancer `claude --protocol zero-shot --lots 1`, vérifier le coût dans `calls.jsonl`, puis les autres lots par fenêtres de 5 h ;
    - garder `--effort high`.
  - **PC GPU :**
    - `pip install -r requirements.txt` plus bitsandbytes ;
    - `huggingface-cli login` et licence Llama 3.1 acceptée ;
    - contrôle préalable : `gen --limit 1` pour chaque modèle × variante. Vérifier que `truncated` vaut false, que les variantes masquées produisent un lipogramme et que la sortie est bien une réécriture en français ;
    - puis `gen` complet, `score`, `table`, et commit de `bench/outputs`, `bench/scores` et `bench/table.md`.
    - En cas de mémoire saturée : passer `masque-beam` à 2 faisceaux dans `configs/bench.yaml`, et le noter.
- [ ] **Étape 3 : `docs/decisions.md`.** Nouvelle section `## 2026-12-02 — Benchmark`, entrée **22**, avec :
  - la composition 60 / 25 / 15 et la graine 20261202 ;
  - le hash (16 premiers caractères du sha256 de `bench100.jsonl`) ;
  - les variantes locales et le protocole frontière (lots de 10, zero-shot / few-shot, nouvelle conversation par lot, réflexion maximale disponible, Claude en `--effort high`) ;
  - la référence `fluency` CroissantLLM (neutre envers les 4 familles) et la définition de `success_rate` ;
  - **le choix du modèle de base (décisions 1 et 12) est suspendu jusqu'aux résultats** ;
  - les limites :
    - réflexion de GPT non contrôlée ;
    - lots de 10 pour les modèles frontière contre texte par texte pour les locaux ;
    - Gatsby cité, non exécuté.
- [ ] **Étape 4 : commit**

```bash
git add bench/README.md bench/gatsby_reference.md docs/decisions.md
git commit -m "bench: runbook, published Gatsby reference, decision 24"
```

### Task 8: vérification de bout en bout et premier lot Claude réel

- [ ] **Étape 1 :** `pytest -q`, puis `pytest -q -m slow tests/test_generate.py tests/test_token_mask.py`. Attendu : tout est vert.
- [ ] **Étape 2 :** smoke test du parcours frontière.
  - Écrire dans `bench/replies/test/zero-shot/lot_01.txt` un objet JSON aux clés `"1"`–`"10"` (valeurs quelconques sans « e »), puis lancer `parse --model test` (`parse` accepte n'importe quel nom de dossier), `score --ref Qwen/Qwen3-0.6B` et `table`.
  - Attendu : une ligne `test / zero-shot` dans le tableau, et 9 fichiers `relance_lot_XX.txt`.
  - Supprimer ensuite `bench/replies/test`, `bench/outputs/test__*`, `bench/scores` et `bench/table.md`.
- [ ] **Étape 3 :** premier lot réel, `python scripts/bench.py claude --protocol zero-shot --lots 1`, puis `parse --model opus-5.5`.
  - Attendu : 10 sorties sur 10, et le modèle réellement utilisé ainsi que le coût visibles dans `calls.jsonl`.
  - Indiquer à l'utilisateur le coût mesuré et le nombre estimé de fenêtres pour les 19 lots restants.
- [ ] **Étape 4 : commit**

```bash
git add bench/replies/opus-5.5 bench/outputs/opus-5.5__zero-shot.jsonl
git commit -m "bench: first Claude Opus lot (zero-shot, lot 01)"
```
