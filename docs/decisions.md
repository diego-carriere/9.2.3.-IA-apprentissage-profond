# Décisions

Chaque entrée : décision, raison, date. Les plus récentes en bas.

## 2026-11-19 — Phase 0 (développement sur CPU, sans GPU)

1. **Développement sur CPU avec Qwen3-0.6B, cible Qwen3-4B-Instruct-2507 sur GPU.**
   Les deux modèles ont le même tokenizer, donc le même masque (vérifié dans `docs/reports/token_mask.md`). Tout le pipeline est testé ici ; sur GPU, seul le nom du modèle change.

2. **Environnement CPU en Python 3.14** (venv `../.venv`, `requirements.txt`). transformers 5.23 et sentence-transformers 6.3 s'y installent. L'environnement GPU (Python 3.12, CUDA ≥ 12.8, Unsloth, bitsandbytes) sera figé à part dans `requirements-gpu.txt`, sur le PC GPU.

3. **Définition du « e » interdit** (`rules.py`) : un caractère est interdit s'il appartient à `FORBIDDEN_CHARS` ou si sa décomposition NFKD en contient un. Cela couvre `e` + accent combinant, ẽ, ę, ainsi que ｅ (pleine chasse) et 𝐞 (mathématique). Au total, 97 caractères Unicode sont interdits. Les positions se calculent sur le texte NFC.

4. **Masque de tokens : règle exacte aux frontières UTF-8 au lieu de « bannir tout token incomplet ».** La règle large du prompt (puis une première version plus fine, qui bannissait tout octet de continuation pouvant terminer *un* caractère interdit) rendait « ù », « û », « ï », « ÿ », « Ù », « Û » et « Ÿ » impossibles à produire : Qwen les tokenise en `Ã` + `¹`, et `¹` termine aussi ẹ (`E1 BA B9`). La règle retenue bannit un seul côté de chaque coupure possible :
   - lead `C3`/`C5` (2 octets, partagés avec les lettres françaises) : on bannit le token qui *commence* par l'octet de continuation interdit (`A9` pour é) ;
   - tout autre lead : on bannit le token qui *finit* par un préfixe incomplet du caractère.
   Test exhaustif sur toutes les paires (fin incomplète × début continuation), environ 200 k pour Qwen, plus 100 k paires aléatoires. Un test de mutation vérifie que le test détecte bien une règle cassée. Résultat : 31,9 % du vocabulaire Qwen interdit.

5. **Tokens spéciaux : seuls EOS et fin de tour (`<|im_end|>`, `<|endoftext|>`) sont autorisés**, et non tous les tokens spéciaux comme le demande le prompt : `<think>`, les appels d'outils, etc. feraient dérailler la génération.

6. **`repetition_penalty` = 1.0 et `no_repeat_ngram_size` = 0 par défaut.** Dans HF, ces deux processeurs voient aussi le prompt : ils pénaliseraient la recopie des mots sans « e » de la source, donc la fidélité. Pour limiter les boucles, on plafonne `max_new_tokens` à 2 × longueur de la source + 32, puis on s'appuie sur la détection de dégénérescence et le best-of-n.

7. **Best-of-n évalué par préfixes** : on génère 16 candidats par texte une seule fois ; le best-of-n pour n se calcule sur les n premiers. Les candidats étant i.i.d., l'estimation est sans biais et coûte 4 fois moins cher que 4 passes.

8. **Embedding pour `sem_sim` : `intfloat/multilingual-e5-small`** (118 M paramètres, environ 470 Mo, tourne sur CPU dans la RAM disponible, multilingue). On utilise le préfixe `query: ` des deux côtés, comme recommandé pour une tâche symétrique. Limite connue : biais lexical. Un lipogramme change forcément de mots, ce qui fait baisser `sem_sim`. On compare donc des variantes entre elles, sans viser un seuil absolu.

9. **`len_ratio` en caractères.** Les lipogrammes emploient des mots de longueur différente ; les caractères sont moins biaisés que les mots.

10. **`fluency` = log-probabilité moyenne par token sous le modèle de base non masqué.** Biais structurel : un lipogramme emploie des mots rares. On n'interprète que des écarts entre variantes ; la notation humaine fait foi. Pour le reranking, on utilise `exp(fluency)`, la probabilité moyenne géométrique par token, déjà dans [0, 1], sans constante arbitraire.

11. **Score composite du reranking** : 0,5 × `sem_sim` + 0,3 × `exp(fluency)` + 0,2 × score de longueur (1 dans [0,7 ; 1,3], décroissance linéaire jusqu'à 0 à 0,5 au-delà). Poids de départ, à revoir après la notation humaine de l'étape 1.

12. **Inférence du 4B en 4-bit (nf4, bitsandbytes).** En bf16, le 4B pèse environ 8 Go et ne tient pas en VRAM. `fluency` est donc mesurée sous le modèle quantifié (impact à vérifier sur un échantillon).

13. **Approximation de la fréquence des tokens dans le rapport du masque : ordre des fusions BPE.** Elle est biaisée vers l'anglais. Elle sera remplacée par des fréquences sur le corpus français une fois celui-ci construit.

14. **Jeu d'évaluation figé : extrait de 19 livres français du domaine public (Project Gutenberg)** via `scripts/build_eval.py` (graine fixe). Le site principal de Gutenberg était en maintenance ; on passe par le miroir `mirrors.xmission.com`. Wikisource renvoyait des extraits vides à cause de la transclusion.
    - 200 phrases (40 par genre : narratif, descriptif, dialogue, argumentatif, technique), 50 paragraphes (10 par genre) et 30 pièges.
    - Tous les auteurs sont morts avant 1915. L'en-tête et la licence Gutenberg sont retirés ; seul le texte du domaine public est conservé.
    - Dialogue : Gutenberg note le tiret `--`, normalisé en `—`. Un paragraphe de dialogue = une suite d'au moins 2 répliques consécutives.
    - Pièges : score automatique (noms propres contenant « e », nombres en lettres, verbes en -ent, guillemets), au moins 2 critères, 3 par livre au maximum.
    - **Limite** : registre exclusivement XIXe siècle ou plus ancien (Descartes, Voltaire). Un jeu moderne complémentaire serait utile pour mesurer la généralisation.
    - **Hash** : `f45b381a316d8715` (sha256 de `data/eval/MANIFEST.sha256`, tronqué), vérifié par `tests/test_eval_set.py`.
    - Ces 19 livres (identifiants Gutenberg dans les champs `source.gutenberg_id`) sont **exclus du corpus d'entraînement**.

15. **Mode A autorisé** (confirmé par l'utilisateur le 2026-11-19) : l'enseignant `claude -p` (abonnement Claude Code) peut générer des données pour entraîner ce petit modèle de cours.

16. **`sem_sim` (e5) mal calibrée (résolu par la décision 19)** : sur le smoke test, elle vaut environ 0,91 pour des sorties à peine intelligibles (les cosinus d'e5 sont tassés dans [0,7 ; 1]). À faire avant l'étape 1 : la recentrer par rapport à une référence de paires non liées (`(sim − sim_aléatoire) / (1 − sim_aléatoire)`), et ajouter un taux de mots hors lexique pour attraper les mots tronqués (« vall », « lumi »), invisibles pour `degenerate_rate`.

17. **Enseignant du mode A : Sonnet en `--effort low` via `claude -p`, protocole à objet JSON numéroté, lots de 10.**
    - Premier essai (tableau JSON, lots de 20) : 19 réponses sur 20, donc tout le lot perdu ; 42 k tokens de réflexion pour un seul appel de 6,5 min.
    - La réflexion ne peut pas être désactivée (ni `alwaysThinkingEnabled`, ni `MAX_THINKING_TOKENS`). `--effort low` donne une qualité équivalente à `medium`. Haiku fait pire : deux fois plus de réflexion, plus d'erreurs.
    - Les réponses manquantes sont redemandées au tour de réparation.
    - Aucune clé API : les variables `ANTHROPIC_API_KEY` et apparentées sont retirées de l'environnement du sous-processus, et `--setting-sources ""` est passé. Le `total_cost_usd` est une estimation au tarif public, non facturée.

18. **Contrôle lexique (pyspellchecker FR + `configs/lexicon_extra.txt`) dans la boucle de réparation et comme filtre.**
    - Sur les 50 premières paires sans ce contrôle, 21 sur 46 contenaient des mots inventés (« musicos », « hannutons », « chadival ») et 34 sur 46 commençaient par une minuscule. Entraîner dessus aurait appris à l'élève la pathologie même qu'on veut corriger.
    - Avec le contrôle : 0 mot inventé, 0 minuscule en tête, 43 paires gardées sur 50 (86 %), environ 0,3 appel par source.
    - Les mots à apostrophe ou trait d'union sont testés en entier, puis par parties. Les clitiques sont acceptés (« dit-on », « va-t-il »).
    - La liste complémentaire ne contient que des mots réels vérifiés (« frangin », « toubib »…).
    - Nouvelle métrique d'évaluation : `oov_rate`.

19. **`sem_sim` recentrée (fait).** `sem_sim = clip((cos − floor) / (1 − floor), 0, 1)`, `floor` = 0,8487 (moyenne du cosinus e5 sur 2 000 paires non liées du même domaine et de longueur proche ; écart-type 0,030), dans `configs/sem_sim_calib.json`, produit par `scripts/calibrate_sem_sim.py`. La valeur brute reste disponible (`sem_sim_raw`).
    - Sur 43 paires enseignant : moyenne 0,54, écart-type 0,135 (avant : 0,93 ± 0,02). Non liées : 0,06 (max 0,36).
    - AUC contre les paires enseignant : non liées 0,99, mots tronqués 0,96, mots mélangés 0,86. Le recentrage est linéaire : il ne change pas le classement, seulement l'échelle (seuils lisibles, poids de `sem_sim` effectif dans le composite ~7 fois plus grand).
    - **Limite** : un charabia dérivé de la cible (mots mélangés) garde un cosinus moyen (0,33 recentré). Il reste à `oov_rate` et `fluency` de l'attraper.
    - **Validation sur 60 paires notées par le modèle (Claude), pas par un humain** (`outputs/calibration/model_rating.csv`, non versionné) : Spearman(`sem_sim`, fidélité 1–5) = 0,78 (≥ 0,5 : e5 est conservé).
    - **`min_sem_sim` = 0,25** : écarte 21 des 30 mauvaises paires (fidélité ≤ 2) pour 1 bonne sur 30. Aucun seuil ne sépare tout : les mauvaises paires restantes sont du charabia dérivé de la cible (mots mélangés ou tronqués, cosinus recentré 0,3–0,5) que `sem_sim` ne peut pas attraper ; elles relèvent de `unknown_words`, `degenerate_reason` et `fluency`.
    - **À confirmer** avec une notation humaine : remplir `outputs/calibration/human_rating.csv` (vierge), puis `calibrate_sem_sim.py --human`.
    - Les `meta.sem_sim` des paires déjà construites sont bruts ; `build_data.py` les refiltrera en échelle recentrée au prochain passage.

## 2026-12-02 — Création des exemples : rétention et consommation de l'abonnement

Constat de départ (2880 sources réécrites, 2408 paires gardées, soit 84 %) : la réflexion représente 94 % des tokens produits par l'enseignant, et le premier passage 81 % du coût (≈ 1870 tokens de réflexion par source). Une réparation coûte ≈ 425 tokens de réflexion par item, sans coût fixe par appel (régression sur 581 appels de réparation : −37 + 425·items). Regrouper les réparations ou agrandir les lots ne fait donc rien gagner. Une fenêtre de 5 h de l'abonnement correspond à ≈ 100 appels, soit ≈ 300 sources.

20. **Journal des réécritures payées** (`data/processed/rewrites.jsonl`, une ligne par source). Le cache est indexé par le texte exact du prompt : toute modification du prompt, du lexique ou des règles de réparation renvoyait donc à l'enseignant tous les lots déjà faits (≈ 50 appels de premier passage du cache appartiennent à d'anciennes versions du prompt, soit une fenêtre de 5 h perdue).
    - `pairs` saute les sources déjà présentes dans le journal et filtre tout le journal ; `pairs --limit 0` refiltre sans aucun appel.
    - Reconstruit depuis le cache avec 0 appel : sorties identiques octet par octet.
    - **Un journal par personne (2026-12-04)** : le journal est la fusion par `id` de tous les `data/processed/rewrites*.jsonl`, versionnés dans git. Chacun écrit dans `rewrites_<nom>.jsonl` (`--journal <nom>`), donc plus de conflit de merge sur un fichier où tout le monde ajoute à la fin. Le format des lignes et `sft/` ne changent pas.
    - `repair` n'écrase plus le journal : il ajoute les lignes corrigées au fichier de celui qui le lance, sans toucher à celui des autres. Pour un même `id`, la version avec le plus de `repairs` gagne, quel que soit le fichier (à égalité, le dernier fichier par ordre alphabétique).

21. **Lexique 3.83 ajouté à pyspellchecker** (lexique.org, CC BY-SA 4.0, 125 k formes, téléchargé dans `data/raw/`). pyspellchecker ignore le passé simple, l'imparfait du subjonctif et le registre familier (fus, prît, mourût, prof, labo…).
    - 500 premiers passages sur 2880 (17 %) partaient en réparation uniquement à cause de ces mots ; avec Lexique, il n'en reste que 192.
    - Rejets `unknown_words` : de 85 à 17. Les mots restants sont surtout inventés (madami, ragalis, goabali).
    - **+61 paires sans aucun appel.** Les mots inventés restent détectés (musicos, vall, lumi, hannutons), et un test le vérifie.
    - **Conséquence** : l'`oov_rate` de l'évaluation change, donc les scores ne sont plus comparables avec ceux calculés avant cette date.

22. **Longueur vérifiée dès la réparation, et rattrapage des rejets réparables.** Avant, 236 des 472 rejets (50 %) étaient des réécritures trop courtes (`len_ratio` < 0,7) : l'enseignant compresse, et la boucle de réparation ne regardait pas la longueur.
    - **Consigne** : `teacher_system()` demande désormais « au moins 80 % de la source ». Cette consigne est réservée à l'enseignant ; elle ne va pas dans `prompts/system.txt`, qui est aussi le prompt de l'élève.
    - **Réparation** : `needs_repair` considère aussi une longueur hors de `[len_ratio_min, len_ratio_max]`, et le prompt de réparation donne la cible en caractères.
    - **Rattrapage** : `build_data.py repair` fait un tour de réparation ciblé sur les lignes du journal encore réparables (« e », mot inconnu, longueur).
    - **Premier tour** : 353 lignes, 31 appels, +211 paires. Mais 49 des 150 paires trop courtes rattrapées l'avaient été en ajoutant du texte à la fin, souvent inventé (« sans jamais un poids lourd »), et 94 paires avaient gagné un « e ».
    - **Décision (utilisateur)** :
      - ces 49 paires sont remises dans leur état d'avant ;
      - la consigne de réparation est durcie : « rends un détail de la source que ta version a omis, jamais un ajout absent de la source » ;
      - un second tour est lancé : 183 lignes, 19 appels, +89 paires.
    - **Garde-fou** : même avec la consigne durcie, 8 des 26 paires rattrapées l'étaient par un ajout en fin de phrase, dont environ la moitié inventé. `is_padding` refuse donc toute réparation qui se contente d'ajouter du texte à la fin de l'ancienne version (11 lignes remises dans leur état d'avant). La règle s'applique aussi aux nouvelles sources.
    - **Bilan** : de 2469 à **2712 paires gardées sur 2880 (94,2 %)**, pour 50 appels (≈ 3,1 $ indicatifs, 240 k tokens de réflexion). Une paire rattrapée coûte ≈ 990 tokens de réflexion, contre ≈ 2600 pour une paire tirée d'une nouvelle source.
    - **Limite** : la fidélité des réparations de longueur n'est vérifiée que par `sem_sim` et quelques lectures. Un remplissage glissé au milieu de la phrase n'est pas détecté.

23. **Test A/B de la consigne finale de l'enseignant : on garde « Vérifie chaque mot lettre par lettre ».** Hypothèse testée : cette phrase fait faire à la réflexion de l'enseignant ce que `is_lipogram` vérifie gratuitement. Variante : « un correcteur automatique vérifie après toi ». Protocole : `scripts/ab_teacher.py --n 50`, sur les 50 sources suivantes non encore réécrites, longueur et garde-fou de la décision 22 actifs.
    - VERIFY : 44/50 paires gardées (88 %), 3032 tokens de réflexion par paire gardée, 1,52 $.
    - NO_VERIFY : 39/50 (78 %), 2373 tokens par paire gardée (−22 %), 1,33 $.
    - Le taux de réussite du premier coup est le même (21 contre 22) : la variante perd ses paires au filtrage final, pas au premier passage. Le coût par paire gardée est le même (≈ 0,034 $).
    - **Règle d'adoption non remplie** (au moins −20 % de réflexion par paire gardée **et** au plus −2 points de rétention) : VERIFY est conservée.
    - **Limite** : 50 sources seulement. Les réponses VERIFY restent en cache et seront réutilisées par le prochain `pairs`.

## 2026-12-02 — Benchmark

24. **Benchmark sans fine-tuning : 4 modèles locaux et 3 modèles frontière sur 100 textes.** Détail dans `docs/superpowers/specs/2026-12-02-benchmark-design.md`, guide dans `bench/README.md`.
    - **Jeu de 100** : 60 phrases, 25 paragraphes, 15 pièges, tirés de `data/eval/` avec la graine 20261202. Figé dans `data/eval/bench100.jsonl`, sha256 (16 premiers caractères) `366a61f7835665a0`, vérifié par `tests/test_bench.py`.
    - **Modèles locaux** (même prompt few-shot, PC GPU 8 Go, 4-bit nf4) : `prompt` (sans masque), `masque` (masque de tokens) et `masque-beam` (masque + beam search à 4 faisceaux), 1 sortie par texte.
    - **Modèles frontière** (Claude Opus 5.5, GPT-6.1 Sol, Gemini 3.1 Pro) : lots de 10 textes, zero-shot et few-shot, nouvelle conversation par lot, réflexion maximale disponible (Claude Opus en `--effort high`). Réponses brutes collées, jamais retouchées.
    - **Notation commune** : `fluency` sous `croissantllm/CroissantLLMBase`, qui n'appartient à aucune des 4 familles candidates (neutre). `success_rate` = part des 100 textes dont la sortie est un lipogramme, non dégénérée, avec `sem_sim` ≥ 0,25 (`min_sem_sim`, décision 19). Une sortie vide ou manquante est un échec.
    - **Le choix du modèle de base à fine-tuner (décisions 1 et 12) est suspendu jusqu'aux résultats.**
    - **Limites** :
      - le niveau de réflexion de GPT n'est pas contrôlé (chat web gratuit) ;
      - les modèles frontière traitent des lots de 10 textes, les locaux un texte à la fois ;
      - « Gatsby without the 'E' » (anglais) est cité dans `bench/gatsby_reference.md`, non exécuté ni comparable.

## 2026-12-04 — Pistes tirées de Gatsby

25. **Pistes tirées de « Gatsby without the 'E' » : A, B, C, D, H.** Extraction des choix de l'article dans `docs/gatsby_paper.md`, analyse dans `docs/gatsby_pistes.md`, design dans `docs/superpowers/specs/2026-12-04-gatsby-pistes-design.md`.
    - **Précision** : le PC GPU du propriétaire a maintenant 20 Go, mais les 4 modèles candidats du benchmark **restent en 4-bit** (décision 12, choix de l'utilisateur du 2026-12-05). Mistral-7B a déjà été généré en 4-bit sur une Tesla T4 de 15 Go (af6ec1c), et Llama-8B en bf16 (environ 16 Go) ne tiendrait pas sur une T4 : changer de précision rendrait les modèles non comparables. La précision de l'ablation (base, `<base>-zs`, `sft`) se décide au moment de la lancer, la même pour les trois entrées. `configs/sft.yaml` reste tel quel pour l'instant.
    - **Sources non régénérées** (choix de l'utilisateur) : aucune piste ne relance l'enseignant ni ne touche aux 2 880 sources réécrites.
    - **A, lignes de référence** : `bench.py baselines` écrit `original__copie` (la source) et `e-delete__suppression` (la source sans ses caractères interdits, `rules.strip_forbidden`), notées comme n'importe quel modèle. 58,3 % des mots du jeu de 100 contiennent un caractère interdit (37,54 % de « e » chez Gatsby, colonne non définie). **Constat** : E-Delete obtient `success_rate` = 0,79 [0,71–0,87] (`oov_rate` 0,459, `gm_100w` 7,42) : le critère de succès laisse passer les mots tronqués. Un seuil `oov_rate ≤ 0,05` le ramène à 0 sans toucher GPT-6.1 Sol zero-shot (0,92). **Question ouverte**, non tranchée : l'ajouter à `success_rate` (`docs/gatsby_pistes.md`, section 3).
    - **B, grammaire** : `gm_100w` = erreurs LanguageTool 6.8 (`"fr"`, serveur local, Java ≥ 17) pour 100 mots (mots d'au moins 2 lettres), sans orthographe (`disable_spellchecking`, appelé **après** l'affectation des catégories, dont le setter remplace l'ensemble ; c'est le rôle d'`oov_rate`), sans la règle `FRENCH_WHITESPACE` (83 des 122 signalements sur les 100 sources : espaces de Gutenberg) ni les catégories `CAT_TYPOGRAPHIE` (tirets, « coeur » → « cœur », alors que « œ » est interdit) et `MULTITOKEN_SPELLING`. Les sources valent 0,73 en moyenne, E-Delete 7,42. Dans `score`, LanguageTool tourne et se ferme avant le chargement du LM (6 Go de RAM).
    - **C, intervalles** : bootstrap par percentiles (1 000 tirages, graine 0, 2,5–97,5 %) sur `success_rate` et `sem_sim_mean`, affichés dans `table.md`. Un écart à l'intérieur des intervalles ne prouve rien. Un test apparié (bootstrap des différences) reste à faire si deux modèles sont proches.
    - **D, best-of-n** : variantes `masque-best16` et `masque-beam20-best16`. Le choix se fait par `rerank.best_of_n` avec `sem_sim` sous `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (plancher 0,1690, sd 0,151, mêmes 2 000 paires non liées qu'e5, `calibrate_sem_sim.py --embedder`) et la `fluency` du modèle qui génère, **jamais** avec e5 ni CroissantLLM, qui notent : l'article, lui, choisit et note avec le même cosinus. Le préfixe `query: ` n'est plus mis que pour les modèles e5.
    - **H, décodage de l'article** : variantes `masque-beam20` et `masque-beam20-best16` (20 faisceaux, `no_repeat_output: 3`). `OutputNoRepeatNGram` n'interdit que les trigrammes de tokens répétés **dans la sortie**, comme le décodeur de T5 dans l'article. **Ajout à la décision 6** : `no_repeat_ngram_size` reste à 0 (celui de transformers voit le prompt et interdirait de recopier la source), mais `no_repeat_output` n'est pas concerné.
    - **Ablation** : la base choisie, `<base>-zs` (même modèle sans exemples, **choix de l'utilisateur**, pour ne pas confondre l'effet du fine-tuning avec celui du prompt) et `sft` passent les 6 variantes (`bench/README.md`, section « Ablation »).
    - **Écarté** : G, balayage d'autres lettres (choix de l'utilisateur) ; post-traitement LanguageTool (gain mesuré par l'outil qui corrige) ; lisibilité TRank (pas d'équivalent français) ; PAWS ; pénalité dans la perte de T5 (`masked_loss` existe) ; NER et cohérence entre paragraphes (textes indépendants).
    - **Limite** : le smoke test CPU de `masque-beam20` manque de mémoire (6 Go) ; la variante est couverte par les tests unitaires et sera vérifiée au contrôle préalable du PC GPU.

## 2026-12-08 — Sens inverse : cibles écrites par un humain

26. **Un lipogramme humain comme cible, l'enseignant écrit la source avec « e ».** Un livre sans « e » (scan PDF, œuvre sous droits) donne les cibles ; l'enseignant réécrit chaque passage en français courant (sens facile : pas de boucle de réparation). La paire d'entraînement est (réécriture → passage du livre). Spec : `docs/superpowers/specs/2026-12-08-sens-inverse-design.md`, plan : `docs/superpowers/plans/2026-12-08-sens-inverse.md`.
    - **Tout reste local** (choix de l'utilisateur) : `data/processed/reverse_sources.jsonl`, `rewrites_reverse.jsonl` (fusionné par `load_journal`) et `sft/` sont ignorés par git ; aucun nom de livre ni d'auteur dans le code, les fichiers ou le domaine (`lipogramme_humain`). L'attribution est un argument de `scripts/build_reverse.py ocr`.
    - **OCR : tesseract** (`tesseract-ocr` + modèle `fra` de `tessdata_best`, 3,97 Mo, sha256 `907743d9…`, copié dans `data/cache/tessdata/`, ignoré), `--psm 4`, 300 ppi, **liste noire des lettres interdites** (le livre n'a aucun « e » : tesseract choisit alors la meilleure autre lettre). Sur 6 pages : mots avec « e » 1,2 % → 0 ; mots hors lexique 7,3 % → 3,0 % (modèle `best`, après recollage des césures). Cache par page rangé dans un sous-dossier nommé d'après les réglages **et le PDF** (un autre scan ne réutilise jamais le texte d'un précédent). La commande complète porte `--tessdata-dir data/cache/tessdata` ; sans ce drapeau, tesseract utilise le modèle du système (moins précis) et ré-OCRise tout sous un autre sous-dossier.
    - **Le compte des « e » sous-estime l'erreur d'OCR** : la plupart des confusions (un « r » lu comme un « t ») ne produisent aucun « e ». D'où les filtres avant l'enseignant, **par phrase** (`clean_runs`) : mot hors lexique ; ponctuation parasite (tiret collé au bord d'un mot, point à l'intérieur d'un mot ou avant une minuscule, points de conduite) ; majuscule au milieu d'un mot (le contrôle lexical ignore les mots capitalisés) ; trois mots entièrement en majuscules de suite (italiques illisibles). Une phrase mal lue coûte la phrase, pas le paragraphe. 1344 phrases écartées sur ~62 700 mots : **927 passages, 39 % des mots**.
    - **`looks_french` retiré du filtre de passages** : ses mots-outils (le, de, et, que, ne, se, elle…) contiennent presque tous un « e » ; il rejetait la prose d'un lipogramme.
    - **Splits** : 90/5/5 par blocs de 20 passages contigus (graine `20261208`) : 846 train, 41 val, 40 test. Les passages voisins ne sont séparés entre train et test qu'aux bords d'un bloc. Un `ocr` relancé **conserve le split des passages déjà connus** (un passage retiré ne décale pas tous les blocs suivants) ; `pairs` signale les lignes du journal sans source. **Choix de l'utilisateur** : le livre est aussi dans val et test (même proportion que l'existant) ; le test mesure donc en partie la mémorisation de ce style.
    - **Garde-fou** : `repair` ignore les lignes `origin: human_lipogram` (`repair_candidates`) ; la cible est la vérité, jamais réécrite par l'enseignant. `meta.origin` de `sft/` vaut `human_lipogram` pour elles.
    - **Résultat** : 927 passages → 846 réécritures gardées (106 appels, le reste perdu côté enseignant : réponse absente, copie ou texte sans « e »). Filtre existant inchangé : 844 paires gardées sur 846 (2 rejets `len_ratio`), soit 766 train, 40 val, 38 test. `sft/` compte 4 208 paires gardées au total (`build_report.json`).
    - **Limites** : des erreurs d'OCR qui sont des mots réels (« sut » pour *sur*) restent dans les cibles ; l'enseignant corrige parfois le sens là où la cible a la faute, ce que `unknown_words` ne voit pas quand le mot est dans la source. Les noms rares et néologismes de l'auteur sont perdus (hors lexique). `XXITI` pour `XXIII` n'est pas détecté. Le style est très marqué (contraintes lexicales de l'auteur) : à pondérer ou retirer à l'entraînement via `meta.domain == "lipogramme_humain"`.

## 2026-12-11 — Méthodes de fine-tuning : qdora et qlora-r64 évalués

27. **qdora (époques 2, 5) et qlora-r64 (entraîné jusqu'à l'époque 5, planification sur 10) évalués sur `bench100`.** Comparaison dans `bench/finetune/sft-gemma-4-e4b_methodes.csv`.
    - **Matériel** : qdora entraîné sur L4, évalué sur un **T4** (15 Go) ; qlora-r64 entraîné et évalué sur T4 (31 h, ≈ 6 h 15 par époque contre ≈ 40 min sur L4 : pas de bf16 natif ; VRAM max 13,5 Go). qlora et qdora ont été entraînés sur L4 : écart numérique possible, a priori bien plus petit que les intervalles de `bench100`.
    - **Résultats (`masque`)** : qdora 0,98 / 0,98, qlora-r64 0,98 / 0,99 (époques 2 / 5), contre qlora 0,97 / 0,99 / 0,94 : écarts à l'intérieur des intervalles. qlora-r64 époque 5 a le moins de mots hors lexique (0,011) et aucun jeton parasite. Sans masque, qdora époque 5 se détache (0,59 contre 0,49 à 0,51).
    - **Perte de validation** minimale à l'époque 2 pour les trois méthodes (qdora 1,171, qlora-r64 1,182), puis sur-apprentissage.
    - **lora-bf16** : lancé sur L4 (≥ 22 Go requis). Sur un GPU de moins de 20 Go, `generate.gpu_except_ple` laisse la table `embed_tokens_per_layer` (5,25 Go, une simple consultation) en RAM : même calcul, pic mesuré 11,6 Go sur le plus long exemple (527 jetons) ; non utilisé pour les résultats ci-dessus.
