# Ce que « Gatsby without the 'E' » apporte à notre projet

Les faits sur l'article sont dans `docs/gatsby_paper.md`. Ce document donne notre lecture : ce qu'on reprend, ce qu'on fait déjà autrement, ce qu'on écarte. Les décisions correspondantes sont dans `docs/decisions.md` (décision 25).

## 1. Les variables

### Les nôtres (par sortie, puis moyennées sur les 100 textes du benchmark)

| Variable | Mesure | Calcul | Lecture |
|---|---|---|---|
| `lipogram_rate` | contrainte | aucun des 97 caractères interdits (e é è ê ë œ, majuscules comprises, et leurs variantes Unicode NFKD) ; une sortie vide compte comme un échec | 1 = tout est conforme |
| `sem_sim` | fidélité | cosinus e5-small entre source et sortie, recentré `(cos − 0,8487) / (1 − 0,8487)` puis borné à [0, 1] ; 0,8487 = cosinus moyen de 2 000 paires sans rapport | 0 = pas plus proche qu'un texte pris au hasard, 1 = identique |
| `fluency` | naturel | log-probabilité moyenne par token sous CroissantLLMBase (1,3 B, hors des 4 familles testées) ; perplexité = exp(−fluency) | plus proche de 0 = plus naturel ; pénalise les mots rares, donc on compare des variantes entre elles |
| `oov_rate` | mots inventés ou tronqués | part des mots de 2 lettres ou plus absents de pyspellchecker FR + Lexique 3.83 + `lexicon_extra.txt` ; ne compte ni les mots à majuscule (noms propres), ni les clitiques, ni les mots recopiés de la source | 0 = aucun mot inventé (« vall », « musicos ») |
| `gm_100w` | grammaire | erreurs LanguageTool en français pour 100 mots, sans orthographe ni typographie Gutenberg (décision 25) | 0 = aucune faute ; les sources valent 0,73 |
| `len_ratio` / `len_in_range` | longueur | caractères de la sortie / caractères de la source ; part des sorties entre 0,7 et 1,3 | 1 = même longueur |
| `degenerate_rate` | sortie inutilisable | vide, tronquée (aucun token de fin), répétitive (moins de 60 % de trigrammes de mots distincts, à partir de 4 trigrammes), préambule (« Voici : … »), copie partielle (moins de 50 % de la longueur et uniquement des mots de la source) | 0 = aucune |
| **`success_rate`** | colonne principale | lipogramme **et** non dégénérée **et** `sem_sim` ≥ 0,25 (`min_sem_sim`, décision 19) | part des 100 textes réussis |
| `_ci` | incertitude | intervalle bootstrap à 95 % (1 000 tirages) sur `success_rate` et `sem_sim_mean` | un écart à l'intérieur des intervalles ne prouve rien |
| % vocab interdit, s/texte, VRAM max | coût (modèles locaux) | part des tokens bloqués par le masque (31,9 % pour Qwen), temps par texte, pic de mémoire | critères pour choisir la base |

`_mean`, `_median` et `_p10` sont la moyenne, la médiane et la valeur sous laquelle se trouvent les 10 % pires textes. Le best-of-n retient le candidat qui maximise `0,5 × sem_sim + 0,3 × exp(fluency) + 0,2 × score de longueur` (1 entre 0,7 et 1,3, puis décroissance linéaire jusqu'à 0 à 0,5 au-delà). Dans le benchmark, son `sem_sim` est calculé avec un autre modèle qu'e5 (section 3, D).

Réglages de génération : `num_beams` (4, et désormais 20 pour la variante tirée de l'article) ; `n` (candidats du best-of-n : 16) ; `temperature` et `top_p` (0,7 et 0,9) ; `no_repeat_ngram_size` et `repetition_penalty` (désactivés, décision 6) ; `no_repeat_output` (3 dans les variantes à 20 faisceaux) ; budget = 2 × la source + 32 tokens.

### Les leurs, et nos équivalents

| Leur variable | Calcul dans l'article | Chez nous |
|---|---|---|
| e% | non défini (37,54 pour l'original ; sans doute la part des mots contenant un « e ») | `lipogram_rate`, binaire et défini. En français, 58,3 % des mots du jeu de 100 contiennent un caractère interdit. |
| CS | cosinus brut de `paraphrase-MiniLM-L6-v2` (anglais), moyenne par paragraphe, non recentré | `sem_sim`, recentré. Sans recentrage, E-Delete obtient déjà 0,61 chez eux. |
| OOV | % de mots hors des « standard dictionaries », noms propres compris (35,56 % pour l'original) | `oov_rate` (noms propres et mots de la source exclus) |
| GM | erreurs LanguageTool par paragraphe, sans normalisation par la longueur | `gm_100w`, pour 100 mots |
| RD | lisibilité TRank, sens non précisé | aucun (pas d'équivalent français fiable) |

## 2. Leurs choix face aux nôtres

| Choix | Gatsby | Nous |
|---|---|---|
| Langue, texte | anglais, un roman (47 094 mots) | français, 100 extraits de 19 livres Gutenberg (phrases, paragraphes, pièges) |
| Évaluation séparée de l'entraînement | aucune | jeu figé et haché, ses 19 livres exclus de l'entraînement (décision 14) |
| Données de fine-tuning | PAWS : des paraphrases ordinaires, sans contrainte | 2 712 paires de vrais lipogrammes produites par un enseignant, filtrées par lexique et longueur (décisions 17 à 22) |
| Contrainte au décodage | `bad_words_ids` : tokens contenant « e » | masque exact aux frontières UTF-8, 97 caractères Unicode, 31,9 % du vocabulaire Qwen (décisions 3 et 4) |
| Beam search | 20 faisceaux | 4, plus une variante à 20 faisceaux (H) |
| Répétitions | no-repeat n-gram 3 | 0 (décision 6), plus `no_repeat_output` 3 limité à la sortie (H) |
| Sélection d'un candidat | cosinus maximal, avec le même cosinus que la notation | composite `sem_sim` + `fluency` + longueur, avec un autre embedder que celui de la notation (D) |
| Post-traitement | troncature, ponctuation, LanguageTool, Proselint | aucun (section 4) |
| Évaluation humaine | aucune | export à noter à l'aveugle prévu (`export_human_csv`), pas encore fait |
| Incertitude | aucun écart-type, aucun test | intervalles bootstrap (C) |
| Code | promis, non publié | dépôt complet, tests pytest |

### Pourquoi nous n'utilisions pas leur no-repeat (décision 6)

`no_repeat_ngram_size=3` de transformers interdit de produire un trigramme de **tokens** déjà présent dans `input_ids`. Pour un modèle décodeur seul (Qwen, Llama, Mistral, Gemma), `input_ids` contient tout le prompt : la consigne, les 5 exemples et le texte source (la documentation de transformers le dit : « for decoder-only models like most LLMs, the prompt is also considered »). Le modèle ne pourrait donc plus recopier un passage de la source sans « e », comme « dans la rue », alors que c'est la façon la plus fidèle de le traduire. D'où la valeur 0 de la décision 6.

Dans l'article, ce réglage accompagne le beam search de T5, un encodeur-décodeur : son décodeur ne voit que la sortie, et l'interdiction ne porte que sur les répétitions internes à la sortie. `OutputNoRepeatNGram` (`src/lipogram/generate.py`) reproduit ce comportement pour nos modèles décodeurs seuls. Il est donc compatible avec la décision 6.

## 3. Pistes retenues

Deux familles : A, B et C améliorent la **mesure** (on sait mieux où on en est) ; D et H peuvent améliorer les **résultats**.

- **A, lignes de référence Original et E-Delete.** Elles donnent l'échelle de nos scores sans aucun modèle. Original fixe le plafond de `fluency` et de `gm_100w` : c'est le niveau du texte du XIXe siècle lui-même. Son `oov_rate` vaut 0 et son `sem_sim` 1, par construction. E-Delete est la méthode la plus bête qui respecte la contrainte. **Résultat :** sur le jeu de 100 (smoke test du 2026-12-05, sans fluency), Original obtient `gm_100w` = 0,73 et E-Delete obtient **`success_rate` = 0,79 [0,71–0,87]**, avec `sem_sim` 0,447, `oov_rate` 0,459 et `gm_100w` 7,42. C'est du même ordre que les premières sorties de GPT-6.1 Sol en zero-shot (0,92 [0,87–0,97]). **Notre critère de succès laisse donc passer du charabia** : e5 reconnaît le sens d'un texte privé de ses « e », et `success_rate` ne regarde pas `oov_rate`. Avec un seuil supplémentaire `oov_rate ≤ 0,05`, E-Delete tombe à 0,00, tandis que GPT-6.1 Sol garde 0,92 en zero-shot (0,89 → 0,86 en few-shot). **À décider** : ajouter ce seuil à `success_rate` (il changerait la définition de la décision 19, donc tous les scores déjà calculés). Rien n'est changé dans le code tant que ce n'est pas décidé.
- **B, grammaire.** Le rendu (section 4.3) promettait un « contrôle des erreurs syntaxiques » qui n'existait pas. `gm_100w` le fournit, avec deux corrections par rapport à l'article : on normalise par la longueur, et on ne compte ni l'orthographe (déjà mesurée par `oov_rate`) ni la typographie de Gutenberg.
- **C, intervalles de confiance.** Avec 100 textes, `success_rate` a un intervalle d'environ ±0,1. Sans lui, on risquerait de choisir le modèle de base sur un écart qui ne veut rien dire.
- **D, best-of-n.** Dans leur ablation, retirer ensemble la multisélection et le beam search fait tomber CS de 0,69 à 0,42 : c'est le deuxième gain après le fine-tuning. Notre benchmark ne gardait qu'une sortie par texte. La variante `masque-best16` en génère 16 et garde la meilleure. Nous corrigeons au passage leur défaut : ils choisissent avec le cosinus qui sert ensuite à noter, ce qui gonfle mécaniquement le score. Chez nous, le choix utilise MiniLM multilingue et la `fluency` du modèle qui génère ; la notation garde e5 et CroissantLLM.
- **H, décodage de l'article.** L'autre moitié de ce gain : `masque-beam20` (20 faisceaux, pas de trigramme répété dans la sortie) et `masque-beam20-best16` (beam search puis multisélection parmi les 16 meilleurs faisceaux, la combinaison de leur modèle complet).

## 4. Pistes écartées

- **G, interdire d'autres lettres** (leur expérience phare) : écartée par l'utilisateur. Le masque le permettrait (`boundary_rules` accepte n'importe quel ensemble de lettres), mais c'est cher en temps de GPU pour un résultat hors du sujet principal.
- **Post-traitement LanguageTool / Proselint** : la correction serait faite par l'outil qui compte ensuite les fautes, donc le gain mesuré tourne en rond. Leur ablation (GM de 2,37 à 0,88) a d'ailleurs ce défaut. Une correction peut aussi réintroduire un « e ».
- **Lisibilité TRank** : pas d'équivalent français fiable.
- **PAWS** : des paraphrases sans contrainte. Nos paires sont de vrais lipogrammes, et l'utilisateur ne veut pas régénérer les 2 880 sources.
- **Pénalité dans la fonction de perte de T5** : notre option `masked_loss` (perte renormalisée sur les tokens autorisés) joue déjà ce rôle, et nos cibles ne contiennent aucun « e ».
- **NER, résolution des pronoms, cohérence entre paragraphes** : nos 100 textes sont des extraits indépendants, il n'y a pas de récit à suivre d'un paragraphe à l'autre.

## 5. Précision et mémoire

- Les 4 modèles candidats du benchmark restent en 4-bit (décision 12) : Mistral-7B a déjà été généré ainsi sur une Tesla T4 de 15 Go, et Llama-8B en bf16 (environ 16 Go) n'y tiendrait pas. Changer de précision en cours de route rendrait les modèles non comparables.
- 20 faisceaux ou 16 séquences ajoutent jusqu'à environ 4 Go de cache au pire : en 4-bit (environ 5 Go pour un 7–8 B), cela tient même sur une T4 (`peak_vram_gb` le dira). La `fluency` des 16 candidats se calcule par lots de 4.
- La machine à 20 Go permettrait l'ablation en bf16, et un fine-tuning LoRA en bf16 au lieu de QLoRA : à décider au moment de les lancer, avec la même précision pour les trois entrées de l'ablation. `configs/sft.yaml` n'est pas modifié ici : il sera pointé vers la base choisie au moment du fine-tuning.

## 6. Protocole d'ablation

Après le choix de la base et le fine-tuning, trois entrées passent les six variantes :

| Entrée | Prompt | Rôle |
|---|---|---|
| `<base>` | avec les 5 exemples | la base dans ses meilleures conditions |
| `<base>-zs` | sans exemples | même modèle, même prompt que le modèle fine-tuné (choix de l'utilisateur) |
| `sft` | sans exemples | le modèle fine-tuné, utilisé comme il a été entraîné |

Variantes : `prompt`, `masque`, `masque-beam`, `masque-beam20`, `masque-best16`, `masque-beam20-best16`.

Lecture du tableau :
- effet du fine-tuning : `<base>-zs` contre `sft`, à variante égale ;
- effet des exemples : `<base>` contre `<base>-zs` ;
- effet du masque : `prompt` contre `masque` ;
- effet du décodage : les variantes entre elles, pour une même entrée.

Contrairement à leur Tableau 3, on sépare le beam search de la multisélection, et chaque écart se lit avec son intervalle de confiance.

## 7. Pour le rapport

### Paragraphe d'état de l'art (à coller)

> Le travail le plus proche du nôtre est *Gatsby without the 'E': Creating Lipograms with LLMs* (Balasubramanian et al., IJCNLP-AACL 2025), qui réécrit *The Great Gatsby* sans la lettre « e ». Les auteurs comparent trois méthodes simples (suppression des « e », synonymes WordNet, GPT-4o en prompt) à des modèles fine-tunés (T5-small, Llama2-7B et Llama3-8B en QLoRA sur le corpus de paraphrases PAWS). Leur décodage filtre les tokens contenant « e » dans un beam search à 20 faisceaux, interdit les trigrammes répétés, puis garde parmi plusieurs candidats celui qui est le plus proche de l'original par similarité cosinus. Un post-traitement (LanguageTool, Proselint) corrige enfin la sortie. Leur ablation attribue l'essentiel du gain au fine-tuning (similarité de 0,23 à 0,69), puis au beam search combiné à la sélection (de 0,42 à 0,69). Le travail a plusieurs limites : il porte sur l'anglais seul ; aucune donnée n'est mise de côté pour l'évaluation ; il n'y a ni évaluation humaine ni mesure d'incertitude ; le même cosinus sert à choisir et à noter ; le code n'est pas publié ; et l'article contient plusieurs incohérences (GPT-4o affiché à 5,94 % de « e » malgré un respect annoncé de 100 %, sens du score de lisibilité non défini). Notre projet transpose la tâche au français, où 58,3 % des mots de notre jeu de test contiennent un caractère interdit. Nous fine-tunons sur de vrais lipogrammes plutôt que sur des paraphrases, appliquons un masque exact aux frontières UTF-8, évaluons sur un jeu figé exclu de l'entraînement, avec des intervalles de confiance, et choisissons les candidats avec un autre modèle que celui qui note.

### Corrections suggérées pour le rendu

- « accès sur la suppression de la lettre "e" » → « axé sur la suppression de la lettre "e" ».
- « Opus 5.5 Sonnet » → « Claude Opus 5.5 ».
- Le beam search de l'article « filtre les tokens contenant "e" » ; il n'« empêche pas la sélection de tokens » en général.
- Gatsby ne peut pas être exécuté (aucun code publié) : c'est une **référence citée**, pas un modèle comparé dans notre benchmark.
- Section 2 : préciser que leur fine-tuning se fait sur des paraphrases (PAWS), pas sur des lipogrammes. C'est la principale différence avec notre approche.
