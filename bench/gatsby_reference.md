# Référence publiée : Gatsby without the 'E' (anglais, non comparable)

Extraction complète des choix de l'article : `docs/gatsby_paper.md`.

Balasubramanian et al., *Gatsby without the 'E': Creating Lipograms with LLMs*, IJCNLP-AACL 2025, [arXiv 2505.20501v2](https://arxiv.org/html/2505.20501v2). Tableau 2 recopié tel quel (légende : « Evaluation metrics on source and lipogram translation text produced from different generative approaches. »). Ordre des colonnes de la page : e%, CS, OOV, GM, RD.

| Model | e% | CS | OOV | GM | RD |
|---|---|---|---|---|---|
| Original | 37.54 | 1.00 | 35.56 | 1.19 | -3.10 |
| E-Delete | 0.00 | 0.61 | 51.32 | 29.26 | -2.21 |
| Synonym | 0.00 | 0.67 | 40.21 | 24.85 | -2.78 |
| GPT-4o | 5.94 | 0.74 | 40.21 | 1.62 | -2.83 |
| T5 | 0.00 | 0.69 | 35.27 | 10.39 | -3.15 |
| Llama2 | 0.00 | 0.65 | 37.41 | 16.40 | -3.75 |
| Llama3 | 0.00 | 0.71 | 36.37 | 1.08 | -3.96 |

## Mises en garde

- **Non comparable.** Le travail est en anglais, sur *The Great Gatsby*. Notre benchmark est en français, sur 100 textes Gutenberg. On cite ces chiffres, on ne les compare pas aux nôtres.
- **Métriques différentes des nôtres.** CS est un cosinus MiniLM non recentré (le nôtre est e5 recentré, décision 19). OOV et GM sont calculés avec LanguageTool (le nôtre : `oov_rate` avec pyspellchecker + Lexique 3.83).
- **Incohérence sur « e ».** GPT-4o affiche 5,94 % de « e », alors que le texte annonce « All of our methods achieved 100% adherence to the 'e'-less constraint ».
- **Sens de RD non précisé.** Le texte parle de « best readability observed for the Llama3 method », alors que Llama3 a la valeur la plus basse (-3,96) ; la page ne dit pas si un RD plus haut ou plus bas est meilleur.
- **Aucun code ni modèle publié.** Rien n'a été exécuté de notre côté.
