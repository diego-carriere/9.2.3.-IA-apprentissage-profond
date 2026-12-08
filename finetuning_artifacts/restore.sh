#!/bin/bash
# Reconstruit models/ (adaptateurs LoRA complets) et data/processed/sft/ depuis finetuning_artifacts/. À lancer depuis la racine du dépôt.
set -e
A=finetuning_artifacts
mkdir -p data/processed/sft && cp $A/data_sft/* data/processed/sft/
for d in $A/adapters/*/epoch_*; do
  meth=$(basename $(dirname $d)); e=$(basename $d)
  out=models/sft_gemma_4_e4b_$meth/$e; mkdir -p $out
  cp $d/adapter_config.json $out/; cp $A/tokenizer/* $out/
  cat $d/adapter_model.safetensors.part* > $out/adapter_model.safetensors
done
echo "restauré :"; ls models/sft_gemma_4_e4b_*/
