# Pistes tirées de « Gatsby without the 'E' » : extraction, analyse, puis A + B + C + D + H

## Contexte

Le rendu (`rendus/9.2.3. IA apprentissage profond - Projet.md`, section 2) cite Balasubramanian et al., *Gatsby without the 'E': Creating Lipograms with LLMs* (IJCNLP-AACL 2025, [arXiv 2505.20501v2](https://arxiv.org/html/2505.20501v2)). Le dépôt n'en garde que le Tableau 2 (`bench/gatsby_reference.md`, recopié tel quel sous `bench/table.md` par `bench.py table`). L'utilisateur veut :
1. tous les choix des chercheurs, enregistrés dans le dépôt ;
2. une analyse de ce que notre projet peut en tirer, **pour le rapport et pour le code** (réponse « les deux »).

Décisions de l'utilisateur pendant le brainstorming :
- **Le PC GPU a désormais 20 Go de VRAM** (au lieu de 8). Le benchmark local passe donc en bf16 (acquis).
- **Ne pas régénérer les 2 880 sources déjà réécrites** par l'enseignant : aucune piste ne relance l'enseignant. Côté code, on ajoute (colonnes, variantes, sous-commandes) sans réécrire de module.
- **Pistes retenues : A, B, C, D, H. G (balayage d'autres lettres) écartée.** Priorité aux pistes qui peuvent améliorer les résultats : D et H. A, B et C améliorent la mesure.
- Best-of-n : choix du candidat avec **un autre modèle d'embeddings que celui de la notation** (paraphrase-multilingual-MiniLM-L12-v2), pour éviter de choisir et de noter avec le même outil, le défaut de l'article.
- Ablation : une entrée **« base sans exemples »** en plus, pour que la comparaison avec le modèle fine-tuné (entraîné sans exemples) ne mélange pas l'effet du fine-tuning et celui du prompt.

## Objectifs

1. `docs/gatsby_paper.md` : extraction fidèle et complète de l'article. Chaque chiffre est revérifié sur la source HTML v2 avant d'écrire.
2. `docs/gatsby_pistes.md` : l'analyse, prête à servir au rapport.
3. **A**, lignes de référence : `original` (la source recopiée) et `e-delete` (la source privée des caractères interdits), notées comme n'importe quelle sortie.
4. **B**, erreurs de grammaire : LanguageTool en français, pour 100 mots, colonne `gm_100w` dans `score` et `table`.
5. **C**, intervalles de confiance : bootstrap à 95 % sur `success_rate` et `sem_sim_mean`.
6. **D**, best-of-n dans le benchmark : variante `masque-best16`, et protocole d'ablation (modèle de base contre modèle fine-tuné, sur les mêmes variantes).
7. **H**, décodage de l'article : 20 faisceaux et interdiction de répéter un groupe de 3 tokens **dans la sortie seulement** (variantes `masque-beam20` et `masque-beam20-best16`).

## Non-objectifs

- G (autres lettres) : écarté par l'utilisateur.
- Régénérer ou réparer les données d'entraînement, ou relancer l'enseignant.
- Le post-traitement LanguageTool ou Proselint : les corrections seraient comptées par l'outil qui les a faites, et une correction peut remettre un « e ».
- La lisibilité TRank : pas d'équivalent français fiable.
- PAWS, la pénalité dans la fonction de perte de T5 (`masked_loss` existe déjà), la détection des noms propres et la résolution des pronoms, la cohérence entre paragraphes (nos 100 textes sont indépendants).
- Un test apparié entre deux modèles (bootstrap des différences). Il est noté dans l'analyse comme suite possible.
- Modifier `rendus/` : le paragraphe corrigé est livré dans `docs/gatsby_pistes.md`, prêt à coller.
- Modifier `configs/sft.yaml`. Les 20 Go le permettraient (LoRA bf16 au lieu de QLoRA), mais c'est un autre chantier, juste noté.

## Anti-objectifs

- **Un gain de `sem_sim` fabriqué par la sélection.** Le best-of-n ne choisit jamais avec e5 ni avec CroissantLLM, qui servent à la notation.
- **Une interdiction de répéter qui voit le prompt.** Elle casserait la décision 6 : il deviendrait interdit de recopier les passages de la source qui n'ont pas de « e ».
- **Des scores existants modifiés en silence.** Les nouvelles colonnes s'ajoutent, les anciennes ne changent pas. Les anciens fichiers de scores sans `gm_100w` ni `_ci` s'affichent avec « — ».
- **Des chiffres de l'article mal recopiés.** Chaque nombre de `docs/gatsby_paper.md` est relu sur la source.
- **Un trailer de co-auteur Claude dans un commit** (CLAUDE.md).

## Contraintes

- Ce PC : CPU, 6 Go de RAM (3 Go libres), Java 25. C'est ici que `score` tourne (bench/README.md). LanguageTool (environ 1 Go, Java) et CroissantLLM (environ 2,7 Go en bf16) **ne doivent pas être chargés en même temps**.
- PC GPU : 20 Go. Un modèle de 7–8 B en bf16 pèse environ 16 Go ; 20 faisceaux ou 16 séquences ajoutent jusqu'à environ 4 Go de cache au pire (prompt few-shot d'environ 700 tokens, source jusqu'à 1 040 caractères, budget de 2 × source + 32). C'est une estimation, que `peak_vram_gb` vérifiera.
- Le jeu de test est figé et haché (`tests/test_eval_set.py`, `tests/test_bench.py`) : on n'y touche pas.
- Des scripts testés (pytest), pas de notebook.
- Fichiers non suivis par git (`bench/outputs/`, `bench/replies/`, `rendus/`, `docs/*.pdf`) : ce travail de l'utilisateur n'est **pas** commité.

## Approches (retenue ← et écartées)

- **Documents** : deux fichiers (extraction factuelle / analyse) ← ; un seul fichier mélangerait les faits et notre avis. `gatsby_reference.md` reste court, avec un lien, parce qu'il est collé dans `table.md`.
- **A** : sous-commande `bench.py baselines` qui écrit deux fichiers de sorties, ensuite notés par `score` et `table` sans rien changer ←. *Écarté :* calculer ces lignes dans `table`, ce qui ferait la notation en double.
- **B** : LanguageTool local via `language_tool_python`, avec la fonction injectée dans `score_items` comme `sim_fn` et `flu_fn` ←. *Écarté :* l'API publique (environ 20 requêtes par minute, textes envoyés à l'extérieur).
- **C** : bootstrap par percentiles, 1 000 tirages, graine fixe, avec la bibliothèque standard ←.
- **D** : sélection par MiniLM multilingue (plancher calibré comme e5) et `fluency` du modèle qui génère ← (choix de l'utilisateur). *Écarté :* sélectionner avec e5.
- **H** : sous-classe de `NoRepeatNGramLogitsProcessor` appliquée aux seuls tokens générés ←, ce qui reproduit le comportement de T5 dans l'article (son décodeur ne voit que la sortie). *Écarté :* `no_repeat_ngram_size` de transformers, qui voit le prompt (la doc de transformers : « for decoder-only models like most LLMs, the prompt is also considered »).

## Ce qui est construit

### 0. Design et plan

Après approbation : copier ce document dans `docs/superpowers/specs/2026-12-04-gatsby-pistes-design.md` et le commiter seul. Ensuite, superpowers:writing-plans écrit `docs/superpowers/plans/2026-12-04-gatsby-pistes.md` (même convention que le benchmark). On exécute ensuite.

### 1. `docs/gatsby_paper.md` (extraction)

Sections : tâche ; données ; méthodes dans l'ordre de l'article ; métriques ; ablation ; expérience des lettres ; tableaux ; exemples ; conclusions et limites ; disponibilité du code ; incohérences. « non précisé » quand l'article ne dit rien. Points à couvrir et à revérifier sur la source :
- **Données** : *The Great Gatsby* (47 094 mots, domaine public), unité = le paragraphe, « first 200 paragraphs » pour l'ablation et les lettres, aucun découpage train/test.
- **Méthodes de référence** : E-Delete ; synonymes WordNet après lemmatisation (sinon, le mot privé de ses « e ») ; GPT-4o en prompt (texte du prompt non publié).
- **Méthodes avancées** :
  - fine-tuning sur PAWS ; QLoRA 4 bits + SFTTrainer pour Llama2-7b-chat-hf et Llama3-8b-Instruct ;
  - T5-small, avec une fonction de perte pénalisant les mots en « e » et la perte de similarité, plus NER et résolution des pronoms ;
  - beam search contraint par `bad_words_ids`, **20 faisceaux**, **no-repeat n-gram 3** ;
  - multisélection par cosinus maximal ;
  - post-traitement : troncature, ponctuation, listes, paragraphes vides, LanguageTool, Proselint.
- **Métriques** : e% (non défini) ; CS = cosinus brut `paraphrase-MiniLM-L6-v2` par paragraphe ; OOV avec des « standard dictionaries » ; GM = erreurs LanguageTool par paragraphe ; RD = TRank (sens non précisé) ; aucune évaluation humaine, aucune variance.
- **Tableaux** : Tableau 2 (déjà dans `gatsby_reference.md`) et Tableau 3 complet (M 0,69/35,04/0,88/−4,00 ; M–FT 0,23/63,17/26,47/−2,21 ; M–(MS,BS) 0,42/35,74/0,93/−3,62 ; M–PS 0,43/36,53/2,37/−4,00).
- **Expérience des lettres** : chaque lettre seule, sous-ensembles, AEIOU ; décroissance « linear » ou « exponential » selon les passages.
- **Disponibilité** : code promis « upon acceptance », non publié ; matériel non précisé.
- **Les 12 incohérences relevées** : e% de GPT-4o contre « 100 % adherence » ; linéaire contre exponentielle ; 3,6 % ; M–PS ; unité de GM ; sens de RD ; ordre de GM ; « most faithful » ; Llama3 différent dans les Tableaux 2 et 3 ; OOV identique pour Synonym et GPT-4o ; « three LLMs » ; « paragraph » qui n'est qu'une phrase.

`bench/gatsby_reference.md` : ajouter une ligne qui renvoie à `docs/gatsby_paper.md`.

### 2. `docs/gatsby_pistes.md` (analyse)

1. **Glossaire des variables** : les nôtres (`lipogram_rate`, `sem_sim` et son plancher 0,8487, `fluency`/perplexité, `oov_rate`, `len_ratio`/`len_in_range`, `degenerate_rate` et ses 5 motifs, `success_rate`/`min_sem_sim`, `_mean`/`_median`/`_p10`, coûts, composite du best-of-n, nouveaux `gm_100w` et `_ci`), les leurs (e%, CS, OOV, GM, RD) et les équivalences. Reprendre les tableaux validés dans la conversation.
2. **Leurs choix face aux nôtres**, point par point :
   - jeu de test séparé de l'entraînement, contre aucun découpage ;
   - lipogrammes produits par distillation, contre paraphrases PAWS ;
   - masque exact aux frontières UTF-8, contre `bad_words_ids` ;
   - 4 faisceaux, contre 20 ;
   - décision 6 et no-repeat, avec l'explication encodeur-décodeur ;
   - composite, contre cosinus seul ;
   - métriques, absence d'évaluation humaine et de variance.
3. **Pistes retenues** (A, B, C, D, H) : pourquoi, effet attendu, et lesquelles visent les résultats (D, H) ou la mesure (A, B, C). Pour A : si E-Delete obtient un `success_rate` non nul, notre critère laisse passer les mots tronqués. Pour D et H : leur ablation attribue 0,42 → 0,69 de CS au beam search et à la multisélection ensemble.
4. **Pistes écartées**, avec leurs raisons (voir Non-objectifs), dont G par choix de l'utilisateur.
5. **Conséquences des 20 Go** : décision 12 caduque pour le benchmark ; `sft.yaml` laissé tel quel (noté).
6. **Protocole d'ablation** (voir 6. ci-dessous) et comment lire le tableau.
7. **Paragraphe d'état de l'art corrigé**, prêt à coller dans le rendu. Il donne une description exacte (PAWS, QLoRA, 20 faisceaux, multisélection, post-traitement, chiffres de l'ablation, limites : anglais seulement, aucune évaluation humaine, incohérences, code non publié) et notre positionnement. Ajouter les corrections suggérées pour le rendu : « accès » → « axé » ; « Opus 5.5 Sonnet » → « Claude Opus 5.5 » ; le beam search « filtre les tokens contenant e » (il n'« empêche pas la sélection de tokens ») ; Gatsby ne peut pas être exécuté (aucun code), donc c'est une référence citée et non un modèle comparé.

### 3. bf16 (consequence of the 20 Go)

`configs/bench.yaml` : `load_in_4bit: false` pour les 4 modèles locaux. Aucune sortie locale n'existe encore, donc rien n'est à refaire. `bench/README.md` et `bench/prompts/gpu-local.md` : retirer `bitsandbytes` de l'installation et remplacer les mentions de 8 Go et de 4-bit.

### 4. A : lignes de référence

- `src/lipogram/rules.py` : `strip_forbidden(text)`, qui retire les caractères interdits du texte NFC en réutilisant `forbidden_positions` (même définition que `is_lipogram`).
- `scripts/bench.py` : sous-commande `baselines`, qui écrit `bench/outputs/original__copie.jsonl` (sortie = source) et `bench/outputs/e-delete__suppression.jsonl` (sortie = `strip_forbidden(source)`). Elle affiche aussi la part des mots du jeu de 100 qui contiennent un caractère interdit, à mettre face aux 37,54 % de « e » de l'article.
- Lecture : Original a `sem_sim` = 1 et `oov_rate` = 0 par construction (les mots de la source ne sont pas comptés), `lipogram` = faux. Sa `fluency` et son `gm_100w` sont le plafond, c'est-à-dire le niveau du texte du XIXe siècle lui-même.
- Test : `strip_forbidden` donne un lipogramme pour les 100 textes ; « Été » → « t » ; un texte sans « e » est inchangé.

### 5. C : intervalles de confiance

- `src/lipogram/bench.py` : `bootstrap_ci(values, n=1000, seed=0)` renvoie (bas, haut) aux percentiles 2,5 et 97,5. `aggregate` ajoute `success_rate_ci` et `sem_sim_mean_ci`.
- `render_table` : ces deux colonnes s'affichent « 0.620 [0.520–0.710] ». Utiliser `.get()` pour toutes les colonnes, afin qu'un ancien fichier de scores affiche « — ».
- Tests : déterministe ; bas ≤ moyenne ≤ haut ; une liste constante donne un intervalle nul ; le tableau s'affiche avec et sans `_ci`.

### 6. D : best-of-n et ablation

- **Déplacer** `candidate_rows` de `scripts/eval.py` vers `src/lipogram/rerank.py`, sans changer son comportement, et ajouter un paramètre `floor=None` transmis à `sem_sim`. `eval.py` l'importe de là.
- `src/lipogram/metrics.py`, `sem_sim_raw` : le préfixe `query: ` n'est mis que pour les modèles e5 (nom contenant `e5`). Le comportement d'e5 ne change pas.
- `scripts/calibrate_sem_sim.py` : option `--embedder NOM`. Pour un autre modèle qu'e5, elle **affiche** le plancher (mêmes 2 000 paires non liées) sans réécrire `configs/sem_sim_calib.json`.
- `configs/bench.yaml` :
  - `select_embedder: {name: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2, floor: <valeur calibrée>}` ;
  - variante `masque-best16: {mask: true, num_beams: 1, n: 16}` ;
  - clé `fewshot` par modèle (vraie par défaut), transmise à `generate(..., fewshot=...)`. Le modèle fine-tuné est entraîné sans exemples (`sft.yaml : fewshot: false`). Deux entrées sont commentées, à activer quand la base sera choisie : `<base>-zs` (même `hf` que la base, `fewshot: false`) et `sft` (chemin `models/sft_<base>/adapter`, `fewshot: false`). Le nom de modèle sert de préfixe au fichier de sorties, donc ces trois entrées ne s'écrasent pas.
- `scripts/bench.py cmd_gen` :
  - si `n` > 1 : générer `n` candidats, puis `candidate_rows` avec l'embedder de sélection et son plancher, la `fluency` étant mesurée sous le modèle qui génère ;
  - puis `best_of_n(rows, strict=mask is not None)` ;
  - sortie `{"text": choisi, "truncated": degenerate == "truncated"}` ;
  - `meta` enregistre `n`, `num_beams` et `select_embedder`.
- **Protocole d'ablation** (décrit dans `gatsby_pistes.md` et `bench/README.md`) : les variantes `prompt`, `masque`, `masque-beam`, `masque-beam20`, `masque-best16` et `masque-beam20-best16` sont lancées sur **trois entrées** : le modèle de base choisi (avec exemples), **le même modèle sans exemples** (entrée `<base>-zs` avec `fewshot: false`, choix de l'utilisateur) et le modèle fine-tuné (sans exemples). Les autres modèles candidats ne font que les 3 variantes d'origine, les autres étant facultatives.
  - Effet du fine-tuning : `<base>-zs` contre `sft`, à variante égale (même prompt, sans exemples). Effet des exemples : `<base>` contre `<base>-zs`.
  - Effet du masque : `prompt` contre `masque`.
  - Effet du décodage : comparer les lignes entre elles.

  Le tableau existant contient déjà toutes ces lignes : pas de nouveau code de tableau.

### 7. H : 20 faisceaux et pas de répétition dans la sortie

- `src/lipogram/generate.py` : `OutputNoRepeatNGram(NoRepeatNGramLogitsProcessor)`, avec `__init__(ngram_size, prompt_len)` et `__call__` qui appelle `super().__call__(input_ids[:, prompt_len:], scores)`. `generate()` reçoit `no_repeat_output: int = 0` ; s'il est > 0, il ajoute ce processeur avec `prompt_len = enc["input_ids"].shape[1]`. `no_repeat_ngram_size` et `repetition_penalty` restent à 0 et 1 (décision 6).
- `configs/bench.yaml` :
  - `masque-beam20: {mask: true, num_beams: 20, no_repeat_output: 3}` ;
  - `masque-beam20-best16: {mask: true, num_beams: 20, n: 16, no_repeat_output: 3}`. C'est la combinaison de l'article : beam search plus multisélection parmi les meilleurs faisceaux.
- `cmd_gen` passe `variant.get("n", 1)` et `variant.get("no_repeat_output", 0)`.
- Tests unitaires du processeur, sans modèle :
  - un trigramme présent seulement dans le prompt reste autorisé ;
  - un trigramme déjà généré est interdit ;
  - avec le petit modèle aléatoire existant (`tests/test_generate.py`), une sortie en beam search avec `no_repeat_output=3` ne répète aucun trigramme de tokens et reste 100 % lipogramme.

### 8. B : grammaire

- `src/lipogram/metrics.py` :
  - `load_grammar_tool()` : `language_tool_python.LanguageTool("fr")`, puis `disable_spellchecking()` (`oov_rate` couvre déjà l'orthographe) et exclusion des catégories de typographie ou d'espaces (conventions Gutenberg) ;
  - `grammar_per_100w(texts, tool) -> list[float]` : nombre d'erreurs × 100 / nombre de mots (`LEX_PART`, au moins 2 lettres), NaN pour un texte vide. L'outil est passé en argument, comme l'embedder.
- `src/lipogram/bench.py score_items` : paramètre `gm_fn=None`, qui ajoute `gm_100w` à chaque ligne (NaN si la sortie est vide ou manquante). `metrics.score_rows` ajoute `gm_100w` aux clés résumées (déjà protégé par `if k in rows[0]`). `_OVERALL` gagne `gm_100w_mean`.
- `scripts/bench.py cmd_score`, pour la mémoire :
  1. une passe LanguageTool sur toutes les sorties distinctes de tous les fichiers ;
  2. `tool.close()` ;
  3. seulement ensuite, chargement de CroissantLLM et de e5, avec `gm_fn` qui lit le cache en mémoire.
- Ajouter `language_tool_python` à `requirements.txt` (régénéré selon CLAUDE.md, en gardant la ligne d'index) et à `requirements-bench.txt`. Au premier lancement, environ 250 Mo de LanguageTool se téléchargent dans le cache utilisateur.
- Tests : faux outil (`.check()` qui renvoie N matches) → valeur pour 100 mots exacte ; texte vide → NaN ; `score_items` sans `gm_fn` garde le comportement actuel ; le tableau affiche « — » sans `gm`.

### 9. Documentation

- `docs/decisions.md`, décision 25 « Pistes tirées de Gatsby » (2026-12-04) :
  - 20 Go → benchmark en bf16 (décision 12 caduque pour le benchmark) ;
  - A, B, C, D, H et les réglages retenus (plancher MiniLM, catégories LanguageTool exclues, pour 100 mots, bootstrap 1 000) ;
  - G écarté par l'utilisateur ;
  - sources non régénérées ;
  - ajout à la décision 6 : `no_repeat_output` n'est pas concerné, puisqu'il ignore le prompt.
- `bench/README.md` et `bench/prompts/gpu-local.md` : Java ≥ 17 pour `score` ; l'étape `baselines` ; les nouvelles variantes et lesquelles lancer ; 20 Go ; le repli en cas de manque de mémoire.

## Réglages fixés après la relecture (mes choix)

- `calibrate_sem_sim.py --embedder` ne calcule **que** le plancher, à partir des paires non liées de `data/processed/sources.jsonl`. Il saute `teacher_pairs()` : `data/processed/sft/` n'existe pas sur ce PC.
- `fluency` sous le modèle qui génère (best-of-n) : `tok.pad_token = tok.pad_token or tok.eos_token`, comme `cmd_score`, parce que les tokenizers de Mistral et de Llama 3.1 n'ont pas de pad.
- Smoke test CPU de `masque-beam20` : s'il manque de mémoire avec 3 Go libres, on s'appuie sur les tests unitaires du processeur et on vérifie la variante au contrôle préalable du PC GPU (`gen --limit 1`). Noter ce qui a été fait.
- `configs/sft.yaml` désigne encore Qwen3-4B-Instruct-2507 : il sera pointé vers la base choisie par le benchmark quand le fine-tuning sera lancé (décision 24, hors de cette session). La ligne « base » de l'ablation est ce modèle-là.

## Annexe : contenu validé dans la conversation (à reprendre dans `docs/gatsby_pistes.md`)

### Nos variables (par sortie, puis moyennées sur les 100 textes)

| Variable | Mesure | Calcul | Lecture |
|---|---|---|---|
| `lipogram_rate` | contrainte | aucun des 97 caractères interdits (e é è ê ë œ, majuscules comprises, et leurs variantes Unicode NFKD) ; une sortie vide compte comme un échec | 1 = tout est conforme |
| `sem_sim` | fidélité | cosinus e5-small source/sortie, recentré `(cos − 0,8487) / (1 − 0,8487)` puis borné à [0, 1] ; 0,8487 = cosinus moyen de 2 000 paires sans rapport | 0 = pas plus proche qu'un texte au hasard, 1 = identique |
| `fluency` | naturel | log-probabilité moyenne par token sous CroissantLLMBase (1,3 B, hors des 4 familles testées) ; perplexité = exp(−fluency) | plus proche de 0 = plus naturel ; pénalise les mots rares, donc on compare des variantes entre elles |
| `oov_rate` | mots inventés ou tronqués | part des mots de 2 lettres ou plus absents de pyspellchecker FR + Lexique 3.83 + `lexicon_extra.txt` ; ne compte ni les mots à majuscule (noms propres), ni les clitiques, ni les mots recopiés de la source | 0 = aucun mot inventé (« vall », « musicos ») |
| `len_ratio` / `len_in_range` | longueur | caractères de la sortie / caractères de la source ; part des sorties entre 0,7 et 1,3 | 1 = même longueur |
| `degenerate_rate` | sortie inutilisable | vide, tronquée (aucun token de fin), répétitive (moins de 60 % de trigrammes de mots distincts, à partir de 4 trigrammes), préambule (« Voici : … »), copie partielle (moins de 50 % de la longueur et uniquement des mots de la source) | 0 = aucune |
| `success_rate` | colonne principale | lipogramme **et** non dégénérée **et** `sem_sim` ≥ 0,25 (`min_sem_sim`, décision 19) | part des 100 textes réussis |
| % vocab interdit, s/texte, VRAM max | coût (modèles locaux) | part des tokens bloqués par le masque (31,9 % pour Qwen), temps par texte, pic de mémoire | critères pour choisir la base |
| `gm_100w` (nouveau, B) | grammaire | erreurs LanguageTool en français pour 100 mots, sans orthographe ni typographie | 0 = aucune faute |
| `_ci` (nouveau, C) | incertitude | intervalle bootstrap à 95 %, 1 000 tirages | un écart à l'intérieur des intervalles ne prouve rien |

`_mean`, `_median`, `_p10` = moyenne, médiane, valeur sous laquelle se trouvent les 10 % pires textes. Le best-of-n retient le candidat qui maximise `0,5 × sem_sim + 0,3 × exp(fluency) + 0,2 × score de longueur` (1 entre 0,7 et 1,3, puis décroissance linéaire jusqu'à 0 à 0,5 au-delà).

Réglages de génération : `num_beams` (4 aujourd'hui, 20 dans l'article) ; `n` (16 candidats dans `eval.py`) ; `temperature` et `top_p` (0,7 et 0,9) ; `no_repeat_ngram_size` et `repetition_penalty` (désactivés, décision 6) ; budget = 2 × la source + 32 tokens.

### Leurs variables et nos équivalents

| Leur variable | Calcul dans l'article | Chez nous |
|---|---|---|
| e% | non défini (37,54 pour l'original ; sans doute la part des mots contenant un « e ») | `lipogram_rate`, binaire et défini |
| CS | cosinus brut de `paraphrase-MiniLM-L6-v2` (anglais), moyenne par paragraphe, non recentré | `sem_sim`, recentré. Sans recentrage, E-Delete obtient déjà 0,61 |
| OOV | % de mots hors des « standard dictionaries », noms propres compris (35,56 % pour l'original) | `oov_rate` (noms propres et mots de la source exclus) |
| GM | erreurs LanguageTool par paragraphe, sans normalisation par la longueur | `gm_100w` (B), pour 100 mots |
| RD | lisibilité TRank, sens non précisé | aucun (pas d'équivalent français) |

### Décision 6 et no-repeat (explication validée)

`no_repeat_ngram_size=3` de transformers interdit de produire un trigramme de **tokens** déjà présent dans `input_ids`. Pour un modèle décodeur seul, `input_ids` contient tout le prompt (consigne, 5 exemples few-shot, source). Le modèle ne pourrait donc plus recopier un passage de la source sans « e » (« dans la rue »), alors que c'est la façon la plus fidèle de le traduire : d'où la valeur 0 de la décision 6. Dans l'article, ce réglage accompagne le beam search de T5, un encodeur-décodeur dont le décodeur ne voit que la sortie : l'interdiction n'y porte que sur les répétitions internes à la sortie. `OutputNoRepeatNGram` reproduit ce comportement.

### Les 12 incohérences de l'article (avec les passages en cause)

1. Le texte annonce « All of our methods achieved 100% adherence to the 'e'-less constraint », mais le Tableau 2 donne e% = 5,94 pour GPT-4o (e% n'est défini nulle part).
2. L'introduction et la liste des contributions parlent d'une « strikingly regular exponential decay » ; la section 5 et la légende de la Figure 4, d'une relation « linear ».
3. Le résumé parle d'« up to 3.6% of the most common letters » ; la section 5, des « 16 least frequent letters (up to letter 'u', with 3.6% frequency) ». Rien ne dit si 3,6 % est une fréquence individuelle ou cumulée.
4. Ablation : le texte dit que retirer le post-traitement augmente la similarité de 0,01, alors que le Tableau 3 donne M = 0,69 et M–PS = 0,43 (−0,26). 0,43 ressemble à une comparaison avec M–(MS,BS) = 0,42.
5. GM est défini comme un nombre moyen de fautes par paragraphe, mais l'ablation écrit « more grammatical mistakes (2.37%) ».
6. Le texte classe la lisibilité « worst for E-Delete … best for Llama3 », ce qui suppose qu'une valeur plus basse est meilleure ; l'ablation écrit « readability difficulty increased to -2.21 », ce qui suppose l'inverse.
7. Le texte dit que Llama3 est le plus proche de l'original pour GM, « followed by T5 and Llama2 », mais GPT-4o (1,62) est plus proche de l'original (1,19) que T5 (10,39).
8. Les contributions affirment que Llama3 est « the most faithful », mais GPT-4o a un CS supérieur (0,74 contre 0,71). Ce n'est vrai que parmi les méthodes qui respectent la contrainte, ce que le texte ne précise pas.
9. Llama3 dans le Tableau 2 (0,71 / 36,37 / 1,08 / −3,96) ne correspond pas au modèle complet M du Tableau 3 (0,69 / 35,04 / 0,88 / −4,00). Le périmètre du Tableau 2 n'est pas indiqué.
10. Synonym et GPT-4o ont exactement le même OOV (40,21) dans le Tableau 2 : coïncidence ou erreur de recopie.
11. Les contributions parlent de « three different LLMs », alors que le Tableau 2 compare quatre approches génératives (GPT-4o, T5, Llama2, Llama3).
12. La section 3 parle d'un « representative source paragraph », alors que le Tableau 1 ne montre qu'une phrase.

Chacune est revérifiée sur la source HTML v2 avant d'être écrite dans `docs/gatsby_paper.md`.

## Laissé au constructeur

- Les identifiants exacts des catégories LanguageTool françaises à exclure : les relever sur la ligne Original, puis les noter dans la décision 25.
- Le chargement de l'adaptateur du modèle fine-tuné par `load()`, soit directement (peft installé), soit après fusion. À vérifier quand il existera.
- Si 20 faisceaux ou 16 séquences dépassent la mémoire sur un modèle de 7–8 B : descendre à 16 puis 12 faisceaux, ou générer les candidats en 2 × 8, et noter la valeur réelle dans `meta`.
- La mise en forme exacte des intervalles dans `table.md`.

## Vérification

1. `pytest -q` : tests existants et nouveaux au vert (`strip_forbidden`, `bootstrap_ci`, `grammar_per_100w` avec un faux outil, `render_table` avec et sans `_ci`/`gm`, `OutputNoRepeatNGram`, `candidate_rows` déplacé, beam masqué avec `no_repeat_output`).
2. Calibration : `python scripts/calibrate_sem_sim.py --embedder sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` affiche un plancher ; `git diff configs/sem_sim_calib.json` est vide.
3. Smoke test sur CPU (ce PC) :
   - `bench.py baselines` ;
   - `gen --model qwen3-0.6b --variant masque-best16 --limit 1` et `--variant masque-beam20 --limit 1` : lipogramme, `meta` rempli ;
   - `score --ref Qwen/Qwen3-0.6B` (LanguageTool réel via Java ; la RAM tient grâce à l'ordre LanguageTool puis LM) ;
   - `table`.

   On vérifie : colonnes `gm_100w_mean` et intervalles présents ; lignes `original / copie` (`sem_sim` 1, `oov` 0, succès 0) et `e-delete / suppression` (succès affiché, à commenter dans l'analyse).
4. Relire `docs/gatsby_paper.md` face à la source HTML v2 : chaque nombre des Tableaux 2 et 3, 20 faisceaux, n-gram 3, 47 094 mots, 200 paragraphes, noms des modèles.
5. Commits par étape, sans `bench/outputs/`, `bench/replies/`, `rendus/` ni le PDF, et sans trailer de co-auteur Claude.
6. Sur le PC GPU, plus tard (hors de cette session) : les nouvelles variantes sur la base choisie, puis sur le modèle fine-tuné ; `peak_vram_gb` à vérifier.
