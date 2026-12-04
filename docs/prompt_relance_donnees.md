# Prompt : relancer la génération d'exemples (500 sources)

À coller dans Claude Code, lancé à la racine du projet. Prérequis : venv activé, commande `claude` connectée à ton compte claude.ai, et le dossier `data/processed/` du propriétaire (`sources.jsonl`, `rewrites.jsonl`) présent dans ta copie : il est gitignoré, donc absent d'un simple clone.

````text
Lis CLAUDE.md et la docstring de scripts/build_data.py. Tu relances la génération d'exemples d'entraînement (mode A), sans écrire de code ni toucher à prompts/, configs/ ou src/.

0. Prérequis. Vérifie que data/processed/sources.jsonl et data/processed/rewrites.jsonl existent. S'il en manque un, arrête-toi et dis-le moi : ne lance JAMAIS `build_data.py corpus` (l'échantillon Wikipédia n'est pas reproductible, mes sources ne correspondraient plus à celles du propriétaire). Vérifie aussi que `claude -p "ok"` répond. Note START = nombre de lignes de rewrites.jsonl.

1. Test. Lance `python scripts/build_data.py pairs --limit 2`. --limit compte des NOUVELLES sources. Vérifie que rewrites.jsonl a gagné exactement 2 lignes et que "stop_reason" vaut null dans data/processed/sft/build_report.json. Si ce n'est pas le cas, arrête-toi et montre-moi l'erreur.

2. Génération. Lance `python scripts/build_data.py pairs --limit 498` (500 au total avec le test). La commande s'arrête proprement à max_calls (300) ou à la limite de l'abonnement (≈ 300 sources par fenêtre de 5 h) : elle est reprenable. Si "stop_reason" n'est pas null, ne boucle pas : dis-moi où elle s'est arrêtée et combien de sources restent (500 − (lignes actuelles − START)). Relancer plus tard avec --limit égal à ce reste.

3. Rapport. Donne-moi : lignes avant/après, build_report.json (kept, rejected_by_reason, needed_repair, repair_success, coût indicatif), et les appels utilisés.

4. Rendu. Ne commit rien (data/ est gitignoré). Extrais tes nouvelles lignes : `tail -n +$((START+1)) data/processed/rewrites.jsonl > rewrites_<mon_prénom>.jsonl` et dis-moi où est le fichier, pour que je l'envoie au propriétaire.
````

Le propriétaire fusionne en ajoutant ces lignes à son `rewrites.jsonl` (en vérifiant qu'aucun `id` n'est déjà présent), puis lance `pairs --limit 0` pour régénérer `sft/`.

Deux personnes ne doivent pas lancer ce prompt sur le même journal : sans `--shard`, elles réécriraient les mêmes sources.
