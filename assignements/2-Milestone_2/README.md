# Milestone 2 — Réécriture lipogrammatique du français (sans « e »)

Groupe : Diego Carrière, Luca Ceccarelli, Irwin Ladrette, Nils Saadi, François Toureille — module 9.2.3 IA & apprentissage profond.

## Contenu du rendu

| fichier | rôle |
|---|---|
| `01_dataset_exploration.ipynb` | Partie A : description, exploration, prétraitement, découpage, fuite de données, limites |
| `02_baseline_experiment.ipynb` | Partie B : benchmark des modèles ouverts sans fine-tuning, sélection de la baseline, analyse d'erreurs |
| `results/` | `table.md` (tableau complet), `scores_summary.csv`, `baseline_choice.json`, `figures/` (8 figures), `scores/` (scores par modèle et variante), `config/` (configuration et matériel des runs) |

Les deux notebooks sont **livrés exécutés** (sorties incluses).

## Rapport expérimental

### Quelles données ont été utilisées ?

Notre tâche : réécrire un texte français **sans aucune lettre « e »** (ni é, è, ê, ë, œ) en gardant le sens. Il n'existe pas de jeu public de lipogrammes français alignés ; nous avons construit deux jeux (détails et visualisations dans le notebook 01).

* **Jeu de test `bench100`** : 100 textes de 19 livres du Projet Gutenberg (domaine public) : 60 phrases, 25 paragraphes, 15 « pièges ». Figé (empreinte sha256 vérifiée par des tests). Il sert de test set à toutes nos comparaisons.
* **Corpus d'entraînement** (pour le futur fine-tuning) : 8 693 textes sources (10 autres livres Gutenberg ≈ 68 % + introductions Wikipédia FR ≈ 32 %, CC BY-SA 4.0) et 3 632 réécritures lipogrammatiques déjà **distillées** depuis Claude Sonnet, dans des journaux séparés par personne (à ce jour deux journaux, 2 882 et 750 lignes). Découpage 90/5/5 déterministe par hachage du texte.
* **Absence de fuite** : livres d'entraînement et de test disjoints ; 0 texte identique et 0 partage de 8-gramme entre `bench100` et tout ce qui sert à l'entraînement (mesuré dans le notebook 01).

### Quelle baseline a été implémentée ?

La baseline n'est pas un modèle jouet : c'est **le meilleur modèle ouvert utilisé sans fine-tuning**, celui que notre modèle fine-tuné devra battre. Pour la choisir, nous avons testé **4 modèles ouverts** (Mistral-7B-Instruct v0.3, Gemma 4 E4B-it, Qwen 3.5 4B, Llama 3.1 8B Instruct ; 4 bits), **sans exemples** (zero-shot : Mistral, Gemma, Qwen) et **avec 5 exemples dans le prompt** (les quatre), × **3 décodages** (`prompt` seul, `masque` de jetons, `masque-beam` à 4 faisceaux) sur `bench100`. Nous les avons comparés à trois modèles frontières (Gemini 3.1 Pro, GPT-6.1 Sol, Claude Opus 5.5) et à deux planchers triviaux (copie, suppression des mots contenant un « e »). Règle de sélection fixée avant de voir les chiffres : plus haut `success_rate` parmi les modèles ouverts sans fine-tuning.

**Baseline principale : Gemma 4 E4B, avec 5 exemples, masque de jetons, 1 faisceau** (0,98). Nous gardons aussi sa version **zero-shot** (0,93) : c'est la seule strictement comparable au futur modèle fine-tuné, qui n'aura pas d'exemples dans son prompt. *(Nous avions d'abord retenu la version zero-shot, seule disponible alors ; les runs avec exemples de l'équipe sont arrivés ensuite et la règle les inclut.)*

### Performance initiale (`bench100`, 100 textes)

`success_rate` = sortie sans « e », non dégénérée et `sem_sim ≥ 0,25` ; intervalle de confiance bootstrap à 95 %.

| modèle / décodage (masque, 1 faisceau sauf mention) | success_rate | sem_sim | mots hors lexique | fautes / 100 mots |
|---|---|---|---|---|
| **Gemma 4 E4B + exemples (baseline principale)** | **0,98 [0,95–1,00]** | 0,54 | 0,10 | 4,7 |
| Gemma 4 E4B zero-shot (référence zero-shot) | 0,93 [0,87–0,97] | 0,51 | 0,14 | 13,1 |
| Llama 3.1 8B + exemples | 0,90 [0,84–0,96] | 0,47 | 0,19 | 6,8 |
| Qwen 3.5 4B + exemples | 0,89 [0,82–0,94] | 0,47 | 0,19 | 7,4 |
| Qwen 3.5 4B zero-shot | 0,72 [0,63–0,80] | 0,42 | 0,33 | 10,0 |
| Mistral-7B zero-shot (avec exemples : 0,60 aussi, mais 17,9 fautes) | 0,60 [0,50–0,70] | 0,34 | 0,31 | 9,4 |
| Gemma 4 E4B + exemples + 4 faisceaux | 0,95 [0,90–0,99] | 0,56 | 0,07 | 4,9 |
| Tous modèles, prompt seul (sans masque) | 0,00 à 0,14 | — | — | — |
| *e-delete (plancher)* | *0,79* | *0,45* | *0,46* | *7,4* |
| *GPT-6.1 Sol, zero-shot* | *0,92* | *0,54* | *0,00* | *1,0* |
| *Gemini 3.1 Pro, zero-shot* | *0,99* | *0,59* | *0,00* | *1,2* |
| *Claude Opus 5.5, zero-shot* | *0,40 [0,30–0,49]* | *0,57* | *0,00* | *1,3* |

Ce que nous en retenons : (1) le prompt seul ne produit presque aucun lipogramme, avec ou sans exemples ; (2) le masque garantit 100 % de sorties sans « e » mais dégrade la qualité ; (3) **les exemples dans le prompt aident beaucoup avec le masque** (Gemma 0,93 → 0,98 et 13,1 → 4,7 fautes pour 100 mots ; Qwen 0,72 → 0,89) ; (4) **le `success_rate` de la baseline (0,98) dépasse celui de GPT-6.1 Sol (0,92) sans que la qualité soit comparable** : **16 % des sorties de la baseline contiennent des jetons parasites** (`matchCondition`, caractères arabes, tirets bas ; 24 % en zero-shot), contre 0 % pour Gemini, GPT et Llama, et 20 % sortent de la fourchette de longueur. Le `success_rate` seul est donc trop indulgent ; c'est la qualité de langue que le fine-tuning devra améliorer ; (5) **Claude Opus 5.5 obtient seulement 0,40** : 59 de ses 100 sorties gardent au moins un « e », alors que sa langue est excellente. Résultat surprenant, lié à un protocole particulier (`claude -p`, lots de 10 textes) : nous le rapportons tel quel et il reste à vérifier.

### Quels problèmes avons-nous rencontrés ?

* **Métrique indulgente** : un texte rempli de jetons parasites ou de mots inventés peut satisfaire `success_rate` (le plancher « e-delete » obtient 0,79 avec 46 % de mots hors lexique). Nous lisons toujours `success_rate` avec `oov_rate`, `gm_100w`, la longueur et l'examen des sorties.
* **Choix de baseline fragile** : Gemma gagne sur `success_rate`, mais son intervalle de confiance **se recoupe avec celui de Llama 3.1** (0,90 [0,84–0,96]), et Llama (0 % de sorties avec jetons parasites) ou Qwen (3 %) écrivent plus proprement. Nous avons gardé la règle annoncée.
* **Calcul** : un benchmark sur T4 coûtait jusqu'à 58 s/texte ; nous avons déplacé les générations sur un GPU L4 de VPS (≈ 3 s/texte). La notation (LanguageTool, Java) a échoué deux fois en local (téléchargement, disque plein) et a été exécutée sur le VPS.
* **Comparabilité** : les modèles frontières reçoivent 10 textes par appel (copier-coller) contre 1 pour les modèles locaux, avec un niveau de réflexion qui a changé en cours de route pour Gemini. La comparaison à la borne haute est donc indicative.
* **Périmètre incomplet** : Llama 3.1 n'a pas de run zero-shot (seulement avec exemples) ; le nombre d'exemples (5) n'a pas été varié ; les runs avec exemples ont été générés sur une Tesla T4 et les runs zero-shot sur un L4 (temps et mémoire non comparables). Des sorties tronquées (`max_new_tokens = 384`) pèsent sur Mistral (70 % en `masque-beam`).
* **Données** : décalage de registre (test XIXᵉ s., entraînement mêlant Wikipédia moderne), de longueur (entraînement surtout des phrases courtes), déséquilibre entre genres, un seul modèle enseignant, ≈ 3 000 paires seulement (notebook 01, §6).

### Quelle est la prochaine expérience ?

Fine-tuner un petit modèle (QLoRA, 4 bits) sur les ≈ 3 000 paires distillées, puis le comparer à **la baseline principale (Gemma 4 E4B avec exemples, 0,98) et à sa version zero-shot (0,93)** sur le même `bench100`, avec le même masque et les mêmes métriques. Le pipeline est prêt (`notebooks/03_finetuning_gemma.ipynb`, essai complet validé sur GPU en mode réduit). Avant cela : ajouter un seuil sur `oov_rate` au `success_rate` pour que la mesure ne récompense plus les jetons parasites, vérifier le résultat d'Opus 5.5 et ajouter un run zero-shot de Llama 3.1. Le fine-tuning doit viser le « 0,98 » des exemples sans les mettre dans le prompt. Hypothèse : le fine-tuning réduit surtout les mots inventés et les fautes de grammaire sans perdre en taux de réussite.

## Obtenir les données et reproduire

Les données sont **dans le dépôt** : Gutenberg est dans le domaine public, Wikipédia est sous CC BY-SA 4.0 (attribution conservée ligne par ligne). Aucune donnée à accès restreint n'est redistribuée.

* `data/eval/bench100.jsonl` : jeu de test ; `data/processed/sources.jsonl` et `data/processed/rewrites*.jsonl` : sources et réécritures (versionnées).
* **Ne jamais relancer `scripts/build_data.py corpus`** : l'échantillon Wikipédia vient de l'API « article aléatoire » et n'est pas reproductible ; on réutilise `sources.jsonl`.
* Les notebooks lisent le dépôt (`src/`, `data/`, `bench/`) : à exécuter **depuis le dépôt**, avec l'environnement Python du projet (`pip install -r requirements.txt` ; scores prêts dans `results/scores/`). Les sorties incluses permettent de les lire sans rien relancer.

Régénérer les sorties des modèles ouverts (GPU CUDA requis ; nous avons utilisé un L4 de 23 Go) :

```bash
python3 -m venv ../.venv-bench && source ../.venv-bench/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-bench.txt accelerate bitsandbytes
pip install -e .
hf auth login                      # certains modèles demandent d'accepter une licence
# ajouter les entrées « -zs » (fewshot: false) à configs/bench.yaml : voir assignements/2-Milestone_2/results/config/bench_vps.yaml
for m in mistral-7b gemma-4-e4b qwen-3.5-4b; do          # zero-shot (entrées « -zs »)
  for v in prompt masque masque-beam; do python scripts/bench.py gen --model $m-zs --variant $v; done
done
for m in mistral-7b gemma-4-e4b qwen-3.5-4b llama-3.1-8b; do   # avec 5 exemples (réglage par défaut ; Llama exige d'accepter sa licence sur Hugging Face)
  for v in prompt masque masque-beam; do python scripts/bench.py gen --model $m --variant $v; done
done
python scripts/bench.py baselines      # copie et e-delete
python scripts/bench.py score          # Java >= 17 requis (LanguageTool) ; télécharge CroissantLLMBase ; --only 'gemma-4-e4b__*' pour noter un seul modèle
python scripts/bench.py table          # écrit bench/table.md
```

Les sorties des modèles frontières ont été obtenues par copier-coller de lots (`bench/kit/`, `bench/replies/`) puis `python scripts/bench.py parse --model <nom>`. Paramètres de génération : `temperature 0,7`, `top_p 0,9`, `max_new_tokens 384`, graine `0 + indice du texte`. Matériel et versions : `results/config/hardware_*.txt` (`-zs` : L4 du VPS ; les autres : Tesla T4).
