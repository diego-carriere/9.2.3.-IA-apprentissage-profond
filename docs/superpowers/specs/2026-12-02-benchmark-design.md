# Benchmark sans fine-tuning : 4 modèles locaux + 3 modèles frontière sur 100 textes

## Contexte et raison

Le rendu (`docs/9.2.3.-ia-apprentissage-profond-projet-equipe-5.pdf`, sections 3 et 4.2) promet un benchmark sur 100 exemples. Il compare de petits modèles open-source exécutés en local (Mistral-7B, llama3.1:8b, gemma4:e4b, qwen3.5:4b) à des modèles frontière (GPT-6.1 Sol, Claude Opus 5.5, Gemini 3.1 Pro). Le benchmark a deux buts :
1. mesurer l'écart avec les modèles propriétaires, sans fine-tuning ;
2. **choisir le modèle de base à fine-tuner.** L'utilisateur ne s'engage plus sur Qwen3-4B (décisions 1 et 12) et attend ce résultat pour choisir parmi les 4 modèles locaux. Le modèle fine-tuné sera ensuite noté sur les mêmes 100 textes.

Répartition (décidée par l'utilisateur) :
- l'utilisateur fait les 4 modèles locaux, Claude Opus et GPT-6.1 Sol (via le chat web, faute d'abonnement) ;
- un camarade fait Gemini 3.1 Pro.

Hypothèse : « Opus 5.5 Sonnet » dans le rendu désigne Claude Opus 5.5. À corriger dans le rapport.

## Objectifs

- Un jeu de test figé de 100 textes, tiré du jeu d'éval existant (`data/eval/`, 280 textes Gutenberg, déjà exclu de l'entraînement).
- 4 modèles locaux × 3 variantes × 100 textes = 1 200 sorties, générées sur le PC GPU (8 Go VRAM).
- 3 modèles frontière × 2 protocoles (zero-shot, few-shot) × 100 textes = 600 sorties, collectées par lots de 10.
- Un calcul des scores identique pour toutes les sorties, avec un seul modèle de référence pour la `fluency`.
- Un tableau final (`bench/table.md`) modèle × variante, plus un détail par type (phrases / paragraphes / pièges), prêt pour le rapport.
- Pour les modèles locaux, des critères pratiques qui aident à choisir la base à fine-tuner : la part du vocabulaire interdite par le masque, les secondes par texte et la VRAM maximale sur le PC GPU.
- **Le modèle spécialisé « Gatsby without the 'E' »** (Balasubramanian et al., IJCNLP-AACL 2025, [arXiv 2505.20501](https://arxiv.org/html/2505.20501v2)) apparaît comme **référence publiée, non comparable**. On reprend les chiffres de leur tableau 2 (méthodes, CS, OOV, RD, GM, % de « e ») dans `bench/gatsby_reference.md`, avec ces mises en garde :
  - le travail est en anglais, sur *The Great Gatsby* ;
  - leurs métriques diffèrent des nôtres : CS = cosinus MiniLM non recentré, OOV et GM via LanguageTool ;
  - leur tableau contient des incohérences : GPT-4o affiche 5,94 % de « e » alors que le texte annonce « 100 % de respect », et le sens du score RD n'est pas précisé.

  `table` ajoute ce fichier tel quel sous les tableaux du benchmark.

## Non-objectifs

- Réimplémenter « Gatsby without the 'E' » (choix de l'utilisateur). Aucun code ni modèle n'est publié et le travail est en anglais uniquement : on cite leurs chiffres publiés (voir Objectifs) sans rien exécuter.
- Le best-of-n dans le benchmark : il reste dans `scripts/eval.py`. Une seule sortie par texte et par variante.
- Le zero-shot pour les modèles locaux : ils reçoivent tous le prompt few-shot.
- Qwen3-4B-Instruct-2507 comme 5e modèle local : l'utilisateur s'en tient aux 4 modèles du rendu.
- La notation humaine et un correcteur grammatical (LanguageTool) : on pourra les ajouter plus tard, `export_human_csv` existe déjà.
- Un jeu de test au registre moderne (limite déjà notée dans la décision 14).

## Anti-objectifs (échecs même si « ça marche »)

- **Un modèle bien noté grâce à des sorties vides, tronquées ou recopiées.** `is_lipogram("")` vaut True : une sortie manquante ou vide doit compter comme un échec.
- **Des prompts différents selon les modèles.** Tous reçoivent le même texte : `prompts/system.txt`, plus `prompts/fewshot.jsonl` en few-shot.
- **Des réponses frontière retouchées à la main.** On ne fait que coller les réponses brutes, puis les lire avec le script.
- **Le travail en cours de l'utilisateur mélangé au benchmark.** Fichiers non commités au départ : `data_build.py`, `metrics.py` (ajout de Lexique 3.83), `build_data.py`, `lexicon_extra.txt`, `docs/decisions.md` (décisions 20–21), des tests et `scripts/ab_teacher.py`. *(mon choix)* **Prérequis : l'utilisateur commite ce travail avant que le benchmark commence.** La décision 21 change `oov_rate` ; si le PC GPU calculait les scores avec l'ancien `metrics.py`, les chiffres ne seraient comparables ni au smoke test ni au futur modèle fine-tuné. Le benchmark devient la décision 22.
- **Une référence de `fluency` qui avantage un candidat.** Le benchmark sert à choisir le modèle de base : la référence ne doit être aucun des 4 modèles, ni de la même famille.

## Contraintes

- Ce PC : CPU, 6 Go de RAM. On n'y fait que le développement et les tests de fumée avec Qwen3-0.6B. Les vraies exécutions se font sur le PC GPU (8 Go, 4-bit nf4 via bitsandbytes, comme `configs/baseline.yaml`).
- Pas d'API payante. Claude passe par `claude -p` sur l'abonnement, dont le quota est partagé avec l'enseignant. Une fenêtre de 5 h vaut environ 100 appels Sonnet en effort bas ; un appel Opus en effort high sur 10 textes coûtera bien plus. *(mon choix)* On lance d'abord 1 lot pour mesurer, puis on étale les 20 appels sur plusieurs fenêtres, chaque lot étant mis en cache. On ne change pas l'effort (`high`) entre les lots, pour qu'ils restent comparables. GPT et Gemini passent par le chat web.
- Le jeu d'éval est figé et haché (`tests/test_eval_set.py`) : on n'y touche pas, on ajoute un fichier à côté.
- Le dépôt est fait de scripts testés (pytest) ; on n'utilise pas de notebook.

## Approches envisagées

- **A. Étendre `scripts/eval.py`** (options pour le sous-ensemble, le beam search, le modèle de référence). Écartée : eval.py génère et calcule les scores dans le même passage, avec le modèle qui génère. Pour noter les sorties des modèles frontière, il aurait fallu le découper quand même.
- **B. Nouveau `scripts/bench.py` à étapes, eval.py inchangé. ← choisie par l'utilisateur.** La génération est séparée du calcul des scores. Toutes les sorties, locales ou frontière, ont le même format et passent par le même calcul.
- **C. Notebook** (convention du TP1). Écartée : peu reproductible, sans tests, pénible à lancer sans surveillance sur le PC GPU.

## Ce qui a été décidé

**Machine** : PC GPU 8 Go, code du projet (transformers), pas Ollama. Ollama ne permet pas de logit bias, donc pas de masque.

**Jeu de 100** : 60 phrases (12 par genre × 5 genres), 25 paragraphes (5 par genre), 15 pièges, tirés de `data/eval/` avec une graine fixe. Le fichier est figé sous `data/eval/bench100.jsonl` : mêmes lignes JSON que la source (id, kind, genre, text, source, license). Il a son propre hash, vérifié par un test et noté dans `docs/decisions.md`.

**Variantes locales** (même prompt : `build_messages(source, fewshot=True)`) :
1. `prompt` : sans masque, échantillonnage (T = 0,7, top_p = 0,9, graine = seed + index), 1 sortie ;
2. `masque` : masque de tokens (`ForbiddenTokensProcessor`, le « logit bias » du rendu), même échantillonnage, 1 sortie ;
3. `masque-beam` : masque + beam search, 4 faisceaux, sans échantillonnage, 1 sortie.

**Protocole frontière** : par lots de 10, identiques pour Claude, GPT et Gemini.
- Les 100 textes sont répartis en 10 lots fixes. Chaque lot mélange les types, pour ne pas mettre 10 paragraphes dans la même réponse.
- Il y a 2 protocoles : zero-shot (`system.txt` seul) et few-shot (`system.txt` + les 5 exemples de `fewshot.jsonl`). Cela fait 20 messages par modèle.
- Chaque message est complet et prêt à coller : consignes, éventuels exemples, puis un objet JSON `{"1": texte, …, "10": texte}`. La réponse attendue est un objet JSON avec les mêmes clés. Le format s'inspire de `teacher_system()` dans `src/lipogram/data_build.py`, sans les consignes propres à l'enseignant (longueur ≥ 80 %, vérification). La consigne « réponds uniquement par le texte réécrit » de `system.txt` est remplacée par la consigne JSON.
- Réflexion : le maximum disponible, sauf Claude en `--effort high`.
  - Claude : `--model opus --effort high` via `claude_cli` (`data_build.py`). Le message complet est envoyé comme prompt, avec un prompt système neutre, comme dans le chat web.
  - GPT et Gemini : le mode de réflexion le plus élevé disponible gratuitement. On note pour chacun le nom exact du modèle affiché, le mode de réflexion et la date. **Limite à écrire dans le rapport** : le niveau de réflexion de GPT n'est pas contrôlé.

**Format commun** : `bench/outputs/<modèle>__<variante>.jsonl`, une ligne `{"id", "output"}` (plus `truncated` pour les modèles locaux).
- Les réponses brutes du chat sont collées dans `bench/replies/<modèle>/<protocole>/lot_XX.txt`.
- Pour Claude, le script écrit lui-même ses réponses au même endroit : ces fichiers servent de cache, et un lot déjà présent n'est pas redemandé.
- Le dossier `bench/` est commité (texte léger) : c'est ainsi que les sorties passent entre machines et entre camarades.

**Calcul des scores** (`score`), sur n'importe quel fichier de sorties, comparé à `bench100.jsonl` :
- par sortie :
  - `lipogram` : une sortie manquante ou vide vaut False ;
  - `sem_sim` (e5 recentré, décision 19) ;
  - `fluency` sous **un modèle de référence unique et neutre**. *(mon choix)* `croissantllm/CroissantLLMBase` (1,3 B, entraîné surtout sur du français), qui n'appartient à aucune des 4 familles candidates. Il est assez petit pour tourner aussi sur ce PC en bf16. Le constructeur vérifie qu'il se charge ; sinon, il prend un autre LM français hors des familles Mistral, Llama, Gemma et Qwen, et le note ;
  - `oov_rate`, `len_ratio`, `degenerate_reason` ;
- agrégats : `score_rows` (`metrics.py`) sur l'ensemble et par type, plus **`success_rate`**. Celui-ci est la part des 100 textes dont la sortie est un lipogramme, non dégénérée, avec `sem_sim` ≥ 0,25 (seuil `min_sem_sim` de la décision 19).
- Le calcul des scores tourne sur le PC GPU, ou sur ce PC si la RAM suffit avec la référence de 1,3 B. L'option `--ref` permet de changer de référence pour un smoke test.
- `gen` enregistre pour chaque modèle × variante, dans `bench/outputs/<modèle>__<variante>.meta.json` :
  - les secondes par texte ;
  - la VRAM maximale ;
  - la part du vocabulaire interdite par le masque (`mask.float().mean()`) ;
  - l'identifiant HF exact ;
  - la date.

**Tableau** (`table`) : `bench/table.md`, une ligne par modèle × variante (par exemple `mistral-7b / masque-beam`, `opus-5.5 / few-shot`).
- Colonnes : `success_rate`, `lipogram_rate`, `sem_sim_mean`, `fluency_mean`, `oov_rate_mean`, `len_in_range`, `degenerate_rate`.
- Un second tableau donne `lipogram_rate` et `sem_sim_mean` par type.
- Un troisième tableau, pour les modèles locaux seulement : % du vocabulaire interdit, secondes par texte, VRAM maximale. Ce sont les critères pratiques du choix de la base.

## Fichiers

- **Nouveau `scripts/bench.py`**, sous-commandes :
  - `subset` : écrit `data/eval/bench100.jsonl` ;
  - `gen --model <clé> --variant <prompt|masque|masque-beam> [--limit N]` : reprend où il s'était arrêté (écrit au fil de l'eau, saute les id déjà faits) ;
  - `kit` : écrit `bench/kit/<protocole>/lot_XX.txt` ;
  - `claude --protocol <zero-shot|few-shot>` : envoie les lots à Opus via `claude_cli`, réponses dans `bench/replies/opus-5.5/…` ;
  - `parse --model <clé>` : lit les réponses (via `parse_json_object`), écrit `bench/outputs/<modèle>__<protocole>.jsonl` et affiche les id manquants par lot. Pour combler un trou, on redemande les id manquants dans le chat, on colle la réponse dans `lot_XX_b.txt`, et les fichiers d'un même lot sont fusionnés ;
  - `score [--ref <modèle>]` ;
  - `table`.
- **Nouveau `configs/bench.yaml`** :
  - modèles (clé → identifiant HF) ;
  - paramètres de génération ;
  - modèle de référence ;
  - entrée `qwen3-0.6b` pour les tests de fumée sur CPU.
- **`src/lipogram/generate.py`** : ajouter un paramètre `num_beams` à `generate()`. S'il est > 1, on passe `do_sample=False` et `num_return_sequences=1`. Le reste ne change pas.
- **`src/lipogram/token_mask.py`** : ajouter `<|eot_id|>` (fin de tour de Llama 3.1) à `END_TOKENS`. Sinon, dans les variantes masquées, Llama ne pourrait s'arrêter que si `eos_token_id` vaut déjà ce token, et toutes ses sorties risqueraient d'être tronquées. Cela ne change pas le masque Qwen, ce token n'existant pas dans son vocabulaire.
- **Nouveau `tests/test_bench.py`** :
  - le tirage des 100 est stratifié et déterministe, et chaque texte vient bien du jeu figé ;
  - aller-retour kit → réponse simulée → parse (avec balises ```json, id manquants, lot `_b`) ;
  - `score` compte une sortie vide ou manquante comme un échec ;
  - le hash de `bench100.jsonl`.
- **`tests/test_generate.py`** : un test du beam search masqué sur le petit modèle aléatoire existant, qui doit produire des sorties 100 % lipogramme.
- **`docs/decisions.md`** : une décision 22 « Benchmark » (composition, hash, protocole, référence `fluency`, limites). On y note que le choix du modèle de base (décisions 1 et 12) est suspendu jusqu'aux résultats.
- **Nouveau `bench/gatsby_reference.md`** : rédigé à la main à partir du tableau 2 du papier, à relire sur la source (chiffres recopiés exactement, URL, mises en garde ci-dessus).
- **Nouveau `bench/README.md`** : guide pas à pas.
  - Pour le camarade de Gemini et pour GPT : où coller, quoi noter.
  - Pour le PC GPU : installation, contrôle préalable, commandes, et commit de `bench/outputs/` depuis le PC GPU.

À réutiliser :
- `lipogram.generate.load/generate/build_messages` ;
- `lipogram.token_mask.load_or_build_mask` (cache par nom de tokenizer, gère BPE octet et SentencePiece) ;
- `lipogram.metrics.load_embedder/sem_sim/fluency/oov_rate/len_ratio/degenerate_reason/score_rows` ;
- `lipogram.rules.is_lipogram` ;
- `lipogram.data_build.claude_cli/parse_json_object/teacher_system` (comme modèle du format des lots).

## Laissé au constructeur

- Les identifiants HF exacts : `mistralai/Mistral-7B-Instruct-v0.3`, `meta-llama/Llama-3.1-8B-Instruct` (licence à accepter sur HF), et ceux de gemma4 E4B et qwen3.5 4B, à vérifier sur HF.
- Vérifier que la version installée de transformers charge gemma4 et qwen3.5. Gemma 4 E4B est multimodal : une autre classe Auto peut être nécessaire.
- La gestion du rôle système par les gabarits de chat de Mistral et Gemma, et la désactivation de la réflexion (qwen3.5, gemma4).
- Si la mémoire sature sur 8 Go : réduire le beam search à 2 faisceaux, ou baisser le budget de tokens, et le noter.
- La façon de répartir les types dans les 10 lots.
- Le texte exact des consignes JSON du kit.

## Vérification

1. `pytest -q` : les tests existants plus les nouveaux sont verts.
2. Smoke test sur CPU (ce PC) :
   - `python scripts/bench.py subset` ;
   - `gen --model qwen3-0.6b --variant masque --limit 3` puis `--variant masque-beam --limit 3` ;
   - `kit` ;
   - une réponse simulée dans `bench/replies/test/…`, puis `parse` ;
   - `score --ref Qwen/Qwen3-0.6B` ;
   - `table`.
   On vérifie que le tableau sort, avec un `lipogram_rate` de 1,0 pour les variantes masquées.
3. Un lot réel Claude (`claude --protocol zero-shot`, 1 lot) pour vérifier l'appel, la lecture et le coût dans le quota.
4. Sur le PC GPU, d'abord un contrôle préalable : `gen --limit 1` pour chaque modèle × variante. Pour chacun, on vérifie :
   - que le modèle se charge ;
   - que le gabarit de chat est correct ;
   - que la sortie n'est pas tronquée (`truncated` = False) ;
   - que les variantes masquées produisent un lipogramme.
5. Ensuite, toujours sur le PC GPU : `gen` complet pour les 4 modèles × 3 variantes, puis `score` et `table`, et enfin le commit de `bench/`.

## Après approbation

Copier ce design dans `docs/superpowers/specs/2026-12-02-benchmark-design.md` et le commiter seul (sans le travail en cours de l'utilisateur). Puis écrire le plan d'implémentation (superpowers:writing-plans).
