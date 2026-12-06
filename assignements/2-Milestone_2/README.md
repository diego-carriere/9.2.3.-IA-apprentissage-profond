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

La baseline n'est pas un modèle jouet : c'est **le meilleur modèle ouvert utilisé sans fine-tuning**, celui que notre modèle fine-tuné devra battre. Pour la choisir, nous avons testé zero-shot **3 modèles ouverts** (Mistral-7B-Instruct v0.3, Gemma 4 E4B-it, Qwen 3.5 4B ; 4 bits) × **3 décodages** (`prompt` seul, `masque` de jetons, `masque-beam` à 4 faisceaux) sur `bench100`, et nous les avons comparés à deux modèles frontières (Gemini 3.1 Pro, GPT-6.1 Sol) et à deux planchers triviaux (copie, suppression des mots contenant un « e »). Règle de sélection fixée avant de voir les chiffres : plus haut `success_rate` parmi les modèles ouverts.

**Baseline retenue : Gemma 4 E4B, zero-shot, avec masque de jetons, 1 faisceau.**

### Performance initiale (`bench100`, 100 textes)

`success_rate` = sortie sans « e », non dégénérée et `sem_sim ≥ 0,25` ; intervalle de confiance bootstrap à 95 %.

| modèle / décodage | success_rate | sem_sim | mots hors lexique | fautes / 100 mots |
|---|---|---|---|---|
| **Gemma 4 E4B + masque (baseline)** | **0,93 [0,87–0,97]** | 0,51 | 0,14 | 13,1 |
| Gemma 4 E4B + masque + 4 faisceaux | 0,85 [0,78–0,91] | 0,51 | 0,12 | 12,2 |
| Qwen 3.5 4B + masque | 0,72 [0,63–0,80] | 0,42 | 0,33 | 10,0 |
| Mistral-7B + masque | 0,60 [0,50–0,70] | 0,34 | 0,31 | 9,4 |
| Gemma / Qwen / Mistral, prompt seul | 0,14 / 0,00 / 0,00 | — | — | — |
| *e-delete (plancher)* | *0,79* | *0,45* | *0,46* | *7,4* |
| *GPT-6.1 Sol, zero-shot* | *0,92* | *0,54* | *0,00* | *1,0* |
| *Gemini 3.1 Pro, zero-shot* | *0,99* | *0,59* | *0,00* | *1,2* |

Ce que nous en retenons : (1) le prompt seul ne produit presque aucun lipogramme ; (2) le masque garantit 100 % de sorties sans « e » mais dégrade la qualité ; (3) **le `success_rate` de la baseline (0,93) dépasse celui de GPT-6.1 Sol (0,92) sans que la qualité soit comparable** : environ **24 % des sorties de la baseline contiennent des jetons parasites** (`matchCondition`, caractères arabes, tirets bas), contre 0 % pour Gemini et GPT, et 27 % sortent de la fourchette de longueur. Le `success_rate` seul est donc trop indulgent ; c'est la qualité de langue que le fine-tuning devra améliorer.

### Quels problèmes avons-nous rencontrés ?

* **Métrique indulgente** : un texte rempli de jetons parasites ou de mots inventés peut satisfaire `success_rate` (le plancher « e-delete » obtient 0,79 avec 46 % de mots hors lexique). Nous lisons toujours `success_rate` avec `oov_rate`, `gm_100w`, la longueur et l'examen des sorties.
* **Choix de baseline fragile** : Gemma gagne sur `success_rate`, mais Qwen+masque (0,72) produit bien moins de jetons parasites (4 % des sorties). Nous avons gardé la règle annoncée, et nous comparerons le fine-tuning aux deux.
* **Calcul** : un benchmark sur T4 coûtait jusqu'à 58 s/texte ; nous avons déplacé les générations sur un GPU L4 de VPS (≈ 3 s/texte). La notation (LanguageTool, Java) a échoué deux fois en local (téléchargement, disque plein) et a été exécutée sur le VPS.
* **Comparabilité** : les modèles frontières reçoivent 10 textes par appel (copier-coller) contre 1 pour les modèles locaux, avec un niveau de réflexion qui a changé en cours de route pour Gemini. La comparaison à la borne haute est donc indicative.
* **Périmètre incomplet** : Llama 3.1 n'a pas été testé (écarté de cette série d'essais), Opus 5.5 n'a pas encore de sorties, et le few-shot n'a été mesuré que pour Mistral. Des sorties tronquées (`max_new_tokens = 384`) pèsent sur Mistral (70 % en `masque-beam`).
* **Données** : décalage de registre (test XIXᵉ s., entraînement mêlant Wikipédia moderne), de longueur (entraînement surtout des phrases courtes), déséquilibre entre genres, un seul modèle enseignant, ≈ 3 000 paires seulement (notebook 01, §6).

### Quelle est la prochaine expérience ?

Fine-tuner un petit modèle (QLoRA, 4 bits) sur les ≈ 3 000 paires distillées, puis le comparer à **cette baseline (Gemma+masque) et à Qwen+masque** sur le même `bench100`, avec le même masque et les mêmes métriques. Avant cela : ajouter un seuil sur `oov_rate` au `success_rate` pour que la mesure ne récompense plus les jetons parasites, et compléter le benchmark (Llama 3.1, few-shot pour Gemma et Qwen, Opus 5.5). Hypothèse : le fine-tuning réduit surtout les mots inventés et les fautes de grammaire sans perdre en taux de réussite.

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
for m in mistral-7b gemma-4-e4b qwen-3.5-4b; do
  for v in prompt masque masque-beam; do python scripts/bench.py gen --model $m-zs --variant $v; done
done
python scripts/bench.py baselines      # copie et e-delete
python scripts/bench.py score          # Java >= 17 requis (LanguageTool) ; télécharge CroissantLLMBase
python scripts/bench.py table          # écrit bench/table.md
```

Les sorties des modèles frontières ont été obtenues par copier-coller de lots (`bench/kit/`, `bench/replies/`) puis `python scripts/bench.py parse --model <nom>`. Paramètres de génération : `temperature 0,7`, `top_p 0,9`, `max_new_tokens 384`, graine `0 + indice du texte`. Matériel et versions : `results/config/hardware_*-zs.txt`.
