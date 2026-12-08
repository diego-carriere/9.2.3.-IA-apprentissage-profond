# Reprise du fine-tuning sur une autre machine

État au 8 décembre 2026. Modèle de base : Gemma 4 E4B-it (`google/gemma-4-E4B-it`). Notebook : `notebooks/03_finetuning_gemma.ipynb`
(variables : `FT_METHOD`, `FT_EPOCHS` = 10, `FT_STOP_EPOCH`, `FT_EVAL_EPOCHS`, `FT_VARIANTS`, `FT_SMOKE`).
La planification du pas d'apprentissage est toujours calée sur 10 époques ; `FT_STOP_EPOCH=5` arrête seulement l'entraînement après l'époque 5, ce qui rend les runs comparables à `qlora` (10 époques).

## Fait (résultats dans le dépôt : `bench/outputs`, `bench/scores`, `bench/finetune`, `bench/table.md`)

* **`qlora`** : 10 époques entraînées, évaluées sur `bench100` aux époques 2, 5, 10 (`prompt` et `masque`). Notebook exécuté : `notebooks/03_finetuning_gemma_qlora_executed.ipynb`.
  * perte de validation : minimale à l'époque 2 (1,168), puis remonte jusqu'à 3,29 (sur-apprentissage net) ; perte d'entraînement 0,014 à l'époque 10.
  * `masque` : success_rate 0,97 (époque 2), **0,99 (époque 5)**, 0,94 (époque 10) ; baseline zero-shot 0,93 ; baseline avec exemples 0,98.
  * mots hors lexique 0,135 → ≈ 0,015 ; fautes de grammaire / 100 mots 13,1 → 1,6 à 2,3. `prompt` seul : 0,14 → 0,45 à 0,49.
* **`qdora`** : entraîné jusqu'à l'époque 5 (arrêt volontaire), adaptateurs `models/sft_gemma_4_e4b_qdora/epoch_01..05` (hors git). **Pas encore évalué** (sorties partielles supprimées), courbe de pertes perdue.

## Reste à faire (dans cet ordre)

1. **Évaluer `qdora`** aux époques 2 et 5 + recalculer sa perte de validation (époques 1 à 5) : `python scripts/eval_qdora.py` (≈ 30 à 60 min, GPU ≥ 12 Go). Écrit `bench/outputs|scores/sft-gemma-4-e4b-qdora-e{2,5}__*` et `bench/finetune/sft-gemma-4-e4b-qdora_pertes_val.csv`.
2. **`qlora-r64`** (LoRA r=64, modèle 4 bits) : `FT_METHOD=qlora-r64 FT_STOP_EPOCH=5 FT_EVAL_EPOCHS=2,5`, ≈ 3 h 30, VRAM ≈ 12 Go.
3. **`lora-bf16`** (LoRA r=16, modèle bf16 non quantifié) : `FT_METHOD=lora-bf16 FT_STOP_EPOCH=5 FT_EVAL_EPOCHS=2,5`, ≈ 3 à 4 h, **VRAM ≈ 18 Go (pic 17,9 Go) : GPU ≥ 22 Go requis** ; jamais essayé sur un entraînement complet (seulement l'essai court).
4. Rapatrier et commiter les résultats ; relire `bench/finetune/sft-gemma-4-e4b_methodes.csv` (comparaison méthodes × époques).

## Prérequis sur la machine

* GPU CUDA ≥ 22 Go (≥ 12 Go suffit pour les points 1 et 2). Environnement : `torch` CUDA, `transformers` 5.x, `peft`, `bitsandbytes`, `accelerate`, `nbclient`, `ipykernel`, `jdk4py` (ou Java ≥ 17), `pip install -e .`, `pip install -r requirements-bench.txt` (voir `bench/README.md`).
* Accès Hugging Face au modèle `google/gemma-4-E4B-it` (`hf auth login`).
* **Tout est dans le dépôt, dossier `finetuning_artifacts/`** (aucun accès au VPS n'est nécessaire). Lancer **une fois**, depuis la racine : `bash finetuning_artifacts/restore.sh`. Il reconstruit :
  * `data/processed/sft/` (train 3 089 / val 165 / test 153, construits sur 3 632 réécritures) : **ne pas régénérer avec `build_data.py`** (le découpage changerait et la comparaison serait faussée) ;
  * `models/sft_gemma_4_e4b_qdora/epoch_01..05` et `models/sft_gemma_4_e4b_qlora/epoch_02, epoch_05` (les `.safetensors`, > 100 Mo, sont découpés en morceaux de 90 Mo à cause de la limite GitHub ; le script les recolle et ajoute le tokenizer).
* `configs/bench.yaml` : le notebook ajoute lui-même, de façon idempotente, l'entrée `sft-gemma-4-e4b-<méthode>-e<époque>` ; `scripts/eval_qdora.py` fait de même pour `qdora`.

## Lancer un notebook en arrière-plan (exemple, `screen` conseillé)

```bash
cd notebooks
FT_METHOD=qlora-r64 FT_STOP_EPOCH=5 FT_EVAL_EPOCHS=2,5 python - <<'EOF'
import nbformat; from nbclient import NotebookClient
nb = nbformat.read("03_finetuning_gemma.ipynb", as_version=4)
NotebookClient(nb, timeout=None, kernel_name="python3").execute()
nbformat.write(nb, "03_finetuning_gemma_qlora-r64_executed.ipynb")
EOF
```

Le notebook affiche l'avancement seulement à la fin : suivre `ls models/sft_gemma_4_e4b_<méthode>/` (un dossier `epoch_XX` par époque terminée, ≈ 40 min par époque en QLoRA, ≈ 2 h 40 en QDoRA sur un L4).
