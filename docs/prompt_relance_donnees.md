# Prompt : relancer la génération d'exemples (500 sources)

À coller dans Claude Code, lancé à la racine du projet. Prérequis : venv activé, commande `claude` connectée à ton compte claude.ai, et `git pull` fait juste avant : `data/processed/sources.jsonl` et les journaux `rewrites*.jsonl` des autres sont versionnés. Chacun écrit dans son propre journal (`--journal <prénom>`), donc pas de conflit de merge ; `pairs` saute toutes les sources déjà présentes dans n'importe quel journal.

````text
Lis CLAUDE.md et la docstring de scripts/build_data.py. Tu relances la génération d'exemples d'entraînement (mode A), sans écrire de code ni toucher à prompts/, configs/ ou src/.

0. Prérequis. Vérifie que data/processed/sources.jsonl et au moins un data/processed/rewrites*.jsonl existent. S'il en manque un (clone ou pull pas à jour), arrête-toi et dis-le moi : ne lance JAMAIS `build_data.py corpus` (l'échantillon Wikipédia n'est pas reproductible, mes sources ne correspondraient plus à celles du propriétaire). Vérifie aussi que `claude -p "ok"` répond. Note START = nombre total de lignes de data/processed/rewrites*.jsonl.

1. Test. Lance `python scripts/build_data.py pairs --limit 2 --journal <mon_prénom>`. --limit compte des NOUVELLES sources. Vérifie que data/processed/rewrites_<mon_prénom>.jsonl contient exactement 2 lignes et que "stop_reason" vaut null dans data/processed/sft/build_report.json. Si ce n'est pas le cas, arrête-toi et montre-moi l'erreur.

2. Génération. Lance `python scripts/build_data.py pairs --limit 498 --journal <mon_prénom>` (500 au total avec le test). La commande s'arrête proprement à max_calls (300) ou à la limite de l'abonnement (≈ 300 sources par fenêtre de 5 h) : elle est reprenable. Si "stop_reason" n'est pas null, ne boucle pas : dis-moi où elle s'est arrêtée et combien de sources restent (500 − (lignes de rewrites_<mon_prénom>.jsonl)). Relancer plus tard avec --limit égal à ce reste.

3. Rapport. Donne-moi : lignes avant/après, build_report.json (kept, rejected_by_reason, needed_repair, repair_success, coût indicatif), et les appels utilisés.

4. Rendu. Commit uniquement `data/processed/rewrites_<mon_prénom>.jsonl` (pas `sft/`, ignoré), puis `git pull --rebase` et `git push`. Dis-moi le nombre de lignes poussées. Ne touche pas aux journaux des autres.
````

Le propriétaire (ou n'importe qui) fait `git pull` puis `pairs --limit 0` pour régénérer `sft/` à partir de tous les journaux. Si deux journaux contiennent le même `id`, la version la plus réparée (`repairs` le plus haut) gagne.

Deux personnes qui lancent `pairs` en même temps, sans avoir tiré les lignes de l'autre, réécriraient les mêmes sources et paieraient deux fois : fais `git pull` avant chaque lancement, et pousse dès la fin.
