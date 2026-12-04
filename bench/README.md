# Benchmark : guide pas à pas

Toutes les commandes se lancent depuis la racine du dépôt, avec `source ../.venv/bin/activate`. Les clés de modèles sont celles de `configs/bench.yaml` (locaux) et `opus-5.5`, `gpt-6.1-sol`, `gemini-3.1-pro` (frontière). Protocoles : `zero-shot`, `few-shot`. Les 20 messages sont déjà dans `bench/kit/<protocole>/lot_XX.txt` (10 lots × 2 protocoles).

## GPT et Gemini (chat web)

Pour chaque protocole et chaque lot :

1. Ouvrir une **nouvelle conversation** et choisir le mode de réflexion le plus élevé disponible.
2. Coller le contenu entier de `bench/kit/<protocole>/lot_XX.txt`.
3. Coller la réponse **brute** dans `bench/replies/<clé>/<protocole>/lot_XX.txt` (`<clé>` = `gpt-6.1-sol` ou `gemini-3.1-pro`).

Puis :

4. Remplir `bench/replies/<clé>/NOTES.md` : nom exact du modèle affiché, mode de réflexion, type de compte, dates.
5. Lancer `python scripts/bench.py parse --model <clé>`. Il écrit `bench/outputs/<clé>__<protocole>.jsonl` et affiche les textes manquants par lot.
6. Pour chaque lot incomplet, `parse` écrit `bench/replies/<clé>/<protocole>/relance_lot_XX.txt`. Envoyer cette relance **dans la même conversation** et coller la réponse dans `lot_XX_b.txt` (même dossier), puis relancer `parse`. Les numéros de la relance sont ceux du lot d'origine.
7. **Ne jamais retoucher une réponse** : seules les réponses brutes sont lues par le script.

## Claude

Les réponses sont demandées à Opus par `claude -p` (`--model opus --effort max`, à garder : baisser l'effort rendrait Claude non comparable à GPT et Gemini). Chaque lot est mis en cache dans `bench/replies/opus-5.5/<protocole>/lot_XX.txt`, un lot déjà présent n'est pas redemandé.

```bash
python scripts/bench.py claude --protocol zero-shot --lots 1
```

Vérifier le coût et le modèle réellement utilisé dans `bench/replies/opus-5.5/zero-shot/calls.jsonl` (`total_cost_usd`, `modelUsage`). Lancer ensuite les autres lots (`--lots 2 3 4 …`, sans `--lots` pour tous) par fenêtres de 5 h, pour les deux protocoles, puis `python scripts/bench.py parse --model opus-5.5`.

## PC GPU (modèles locaux)

1. Installation : `pip install -r requirements.txt` puis `pip install bitsandbytes` (4-bit nf4, absent de `requirements.txt`).
2. `hf auth login` (la commande `huggingface-cli login` n'existe plus avec `huggingface_hub` 2.x) et licence Llama 3.1 acceptée sur la page du modèle `meta-llama/Llama-3.1-8B-Instruct`.
3. **Contrôle préalable**, pour chaque modèle (`mistral-7b`, `llama-3.1-8b`, `gemma-4-e4b`, `qwen-3.5-4b`) × variante (`prompt`, `masque`, `masque-beam`) :
   ```bash
   python scripts/bench.py gen --model <modèle> --variant <variante> --limit 1
   ```
   Lire `bench/outputs/<modèle>__<variante>.jsonl` : `truncated` vaut `false`, les variantes masquées donnent un lipogramme (aucun « e »), et la sortie est une réécriture en français du texte, pas une réponse à celui-ci.
4. Génération complète (reprend où elle s'est arrêtée) : même commande sans `--limit`, pour chacun des 12 couples.
5. Scores et tableau :
   ```bash
   python scripts/bench.py score
   python scripts/bench.py table
   git add bench/outputs bench/scores bench/table.md
   ```
   puis commiter. `score` charge la référence `fluency` `croissantllm/CroissantLLMBase`.
6. **Mémoire saturée** : passer `masque-beam` à `num_beams: 2` dans `configs/bench.yaml`, et le noter (dans `docs/decisions.md` et dans le commit).
