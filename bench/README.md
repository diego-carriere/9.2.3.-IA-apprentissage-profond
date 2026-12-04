# Benchmark : guide pas à pas

Toutes les commandes se lancent depuis la racine du dépôt, avec le venv du projet activé (`source ../.venv/bin/activate` chez le propriétaire ; `../.venv-bench` dans les prompts ci-dessous). Les clés de modèles sont celles de `configs/bench.yaml` (locaux) et `opus-5.5`, `gpt-6.1-sol`, `gemini-3.1-pro` (frontière). Protocoles : `zero-shot`, `few-shot`. Les 20 messages sont déjà dans `bench/kit/<protocole>/lot_XX.txt` (10 lots × 2 protocoles).

## Prompts prêts à l'emploi

Tous les collaborateurs ont accès au dépôt. Chacun lance **Claude Code à la racine de son clone** et colle le prompt correspondant : il installe, lance, vérifie et pousse les résultats sur `main`, sans que personne n'écrive de code.

| Étape | Prompt | Qui | Prérequis |
|---|---|---|---|
| Modèles locaux (4 × 3 variantes) | `bench/prompts/gpu-local.md` | PC avec GPU NVIDIA | Compte Hugging Face, licence Llama 3.1 acceptée |
| GPT en chat web | `bench/prompts/gpt-web.md` | compte ChatGPT | Claude Code + extension Claude in Chrome, ChatGPT connecté |
| Gemini en chat web | `bench/prompts/gemini-web.md` | compte Gemini | Claude Code + extension Claude in Chrome, Gemini connecté |

Les prompts poussent uniquement des fichiers dont le nom est propre à leur étape (`bench/outputs/<modèle>__<variante>.jsonl`, `bench/replies/<clé>/…`) : plusieurs personnes peuvent travailler en parallèle sans conflit. Le calcul des scores (`score`, `table`) se fait ensuite une seule fois, par le propriétaire, une fois tout fusionné.

Les sections ci-dessous décrivent la même chose à la main.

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

Les réponses sont demandées à Opus par `claude -p` (`--model opus --effort high`, à garder : baisser l'effort rendrait Claude non comparable à GPT et Gemini). Chaque lot est mis en cache dans `bench/replies/opus-5.5/<protocole>/lot_XX.txt`, un lot déjà présent n'est pas redemandé.

```bash
python scripts/bench.py claude --protocol zero-shot --lots 1
```

Vérifier le coût et le modèle réellement utilisé dans `bench/replies/opus-5.5/zero-shot/calls.jsonl` (`total_cost_usd`, `modelUsage`). Lancer ensuite les autres lots (`--lots 2 3 4 …`, sans `--lots` pour tous) par fenêtres de 5 h, pour les deux protocoles, puis `python scripts/bench.py parse --model opus-5.5`.

## PC GPU (modèles locaux)

1. **Installation** (venv hors du dépôt, Python ≥ 3.12). `requirements.txt` fige PyTorch **CPU** : ne pas l'utiliser ici.
   ```bash
   python3 -m venv ../.venv-bench && source ../.venv-bench/bin/activate
   # PyTorch avec CUDA : commande de https://pytorch.org/get-started/locally/ (choisir la version CUDA compatible avec `nvidia-smi`)
   pip install -r requirements-bench.txt accelerate bitsandbytes
   python scripts/bench.py --help      # vérifie que tout s'importe
   python -c "import torch; print(torch.cuda.is_available())"   # doit afficher True
   ```
   `bitsandbytes` (4-bit nf4) et `accelerate` (`device_map`) ne sont pas dans `requirements-bench.txt`, qui sert aussi aux étapes chat web sans GPU. Les modèles candidats restent en 4-bit (décision 25) : Mistral-7B a déjà été généré ainsi sur une Tesla T4 de 15 Go.
2. **Hugging Face** : `hf auth login` (la commande `huggingface-cli login` n'existe plus avec `huggingface_hub` 2.x). Contrôlé le 2026-12-04 avec l'API Hugging Face : les quatre modèles existent, et **seul `meta-llama/Llama-3.1-8B-Instruct` est à accès restreint** (licence à accepter sur sa page, avec le compte qui a fait `hf auth login`, approbation manuelle possible).
3. **Contrôle préalable**, pour chaque modèle (`mistral-7b`, `llama-3.1-8b`, `gemma-4-e4b`, `qwen-3.5-4b`) × variante (`prompt`, `masque`, `masque-beam`) :
   ```bash
   python scripts/bench.py gen --model <modèle> --variant <variante> --limit 1
   ```
   Lire `bench/outputs/<modèle>__<variante>.jsonl` : `truncated` vaut `false`, les variantes masquées donnent un lipogramme (aucun « e »), et la sortie est une réécriture en français du texte, pas une réponse à celui-ci.
4. **Génération complète** (reprend où elle s'est arrêtée) : même commande sans `--limit`, pour chacun des couples. Les lancer **l'un après l'autre** sur un même GPU : `peak_vram_gb` et `sec_per_text` des fiches `.meta.json` seraient faussés en parallèle.
5. **Résultats** : commiter `bench/outputs/<modèle>__*.jsonl` et `bench/outputs/<modèle>__*.meta.json`, puis pousser sur `main` (`git pull --rebase origin main` avant). Les scores sont calculés ensuite par le propriétaire :
   ```bash
   python scripts/bench.py baselines  # lignes de référence original / e-delete (décision 25)
   python scripts/bench.py score      # LanguageTool, puis la référence fluency croissantllm/CroissantLLMBase (1,3 Md)
   python scripts/bench.py table
   git add bench/scores bench/table.md
   ```
   `score` n'a pas besoin de GPU (le Lexique se télécharge seul dans `data/raw/`). Il demande **Java ≥ 17** pour LanguageTool (environ 260 Mo téléchargés au premier lancement), qui tourne et se ferme avant le chargement de CroissantLLM. Si la RAM du propriétaire ne suffit pas pour CroissantLLM, un PC GPU fait cette étape.
6. **Mémoire saturée** : ne rien changer seul. Si `masque-beam` sature la VRAM d'un modèle, prévenir le propriétaire : le passage à `num_beams: 2` dans `configs/bench.yaml` doit s'appliquer aux **quatre** modèles pour rester comparable, et se note dans `docs/decisions.md`.

## Ablation (après le choix de la base, décision 25)

Une fois la base choisie et le fine-tuning fait, décommenter dans `configs/bench.yaml` les entrées `<base>-zs` (même `hf` que la base, `fewshot: false`) et `sft` (adaptateur, `fewshot: false`), avec la même précision que la base (4-bit ou bf16, décidé au lancement). Les six variantes `prompt`, `masque`, `masque-beam`, `masque-beam20`, `masque-best16` et `masque-beam20-best16` sont **obligatoires** sur ces trois entrées : la base (avec exemples), `<base>-zs` et `sft`. Elles sont facultatives sur les autres modèles candidats.

- Effet du fine-tuning : `<base>-zs` contre `sft`, à variante égale (même prompt, sans exemples). Effet des exemples : `<base>` contre `<base>-zs`. Effet du masque : `prompt` contre `masque`. Effet du décodage : les variantes entre elles.
- `masque-beam20` reprend le décodage de l'article Gatsby : 20 faisceaux, sans trigramme de tokens répété **dans la sortie** (`no_repeat_output`, compatible avec la décision 6). `masque-best16` choisit le meilleur de 16 candidats avec `select_embedder` (MiniLM multilingue), jamais avec e5 qui sert à noter.
- **Mémoire saturée** sur un modèle de 7–8 Md (20 faisceaux ou 16 séquences ajoutent jusqu'à environ 4 Go de cache ; la `fluency` des candidats se calcule par lots de 4) : passer `num_beams` à 16 puis 12, et pour `masque-beam20-best16` descendre `n` avec lui (`n` ≤ `num_beams`, sinon `generate` s'arrête) ; pour `masque-best16`, passer `n` à 8. Le changement vaut pour les trois entrées de l'ablation. La valeur réelle se note dans le `meta` et dans `docs/decisions.md`.
- Commandes et vérifications : comme le point 3 ci-dessus (`gen --limit 1`, puis la génération complète).
