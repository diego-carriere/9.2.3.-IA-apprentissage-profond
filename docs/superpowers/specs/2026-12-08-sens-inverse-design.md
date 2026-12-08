# Données du sens inverse (sans « e » → avec « e ») à partir d'un lipogramme humain

## Intention

Agrandir le jeu d'entraînement e → sans e avec des cibles **écrites par un humain**, tirées d'un roman-lipogramme publié (aucun « e » dans le texte). Le texte du livre est la cible. L'enseignant (Claude) fait le sens facile : il réécrit chaque passage en français courant, avec des « e ». La paire d'entraînement est (réécriture avec « e » → passage du livre).

Pourquoi : écrire du français normal est bien moins cher et moins fragile qu'écrire un lipogramme. Plus de boucle de réparation pour le « e », ni de rejets pour mots inventés dus à l'enseignant. Les cibles sont de vrais lipogrammes, pas des imitations.

## Objectifs / non-objectifs / anti-objectifs

- **Objectifs** : ~1000 paires en plus, mêmes splits 90/5/5 que l'existant, même format `sft/` que le sens e → sans e, sans toucher aux scores comparables (`data/eval`, `bench100` inchangés).
- **Non-objectifs** : pas de nouvelle métrique, pas de changement du filtre existant, pas d'évaluation sur ce livre dans `data/eval`.
- **Anti-objectif** : le texte du livre (sous droits jusqu'en 2052) ne doit jamais entrer dans git, ni dans une fenêtre où `repair` pourrait le remplacer par du texte de l'enseignant.

## Contraintes

- **Droits** (décision utilisateur) : tout reste local. `data/raw/` et `data/processed/*` sont déjà ignorés par git, sauf `sources.jsonl` et `rewrites.jsonl`, qu'on n'utilise pas ici. Aucun nom de fichier ou de domaine ne nomme le livre.
- Le PDF est un scan sans texte (159 pages-images bitonales, 173 ppi, deux pages du livre par page de PDF). L'OCR est obligatoire.
- Enseignant : même `Teacher` (Claude Code CLI, abonnement, cache disque, plafond `max_calls`).
- Pas de nouvelle dépendance Python : on appelle `pdftoppm` et le binaire `tesseract` par `subprocess`.

## Approches

- **A. S'insérer dans le pipeline existant** (retenue). Nouveau script frère de `build_data.py`. Les lignes ont le format du journal et `load_journal()` les fusionne via le glob `rewrites*.jsonl`. `build_data.py pairs --limit 0` régénère alors `sft/` avec tout.
- **B. Pipeline parallèle** avec son propre `sft_*/` et son propre filtre. Écartée : filtre dupliqué, entraînement à brancher sur deux dossiers.
- **OCR** : pip (rapidocr/easyocr) ou tesseract. Choix utilisateur : **tesseract** (`tesseract-ocr` + `tesseract-ocr-fra`, installés par l'utilisateur avec `sudo`, qui demande un mot de passe).

## Conception

1. **`scripts/build_reverse.py ocr`**
   - `pdftoppm` → une image par page de PDF ; chaque image est coupée en deux au milieu (une image par page de livre) ; bords bruités rognés.
   - `tesseract -l fra`, puis recollage des césures de fin de ligne (« racon-/tait » → « raconTait »).
   - **Contrôle** : le livre n'a aucun « e ». Le script rapporte, par page, les mots contenant un « e » (= erreurs d'OCR). Une page au-dessus d'un seuil est signalée. Le titre, le nom de l'auteur et les éventuelles pages de garde sont retirés à la main ou par liste d'exclusion.
   - Découpe en passages de 8 à 120 mots (phrases ou paragraphes, mêmes bornes que `configs/data.yaml`), écrits dans `data/processed/reverse_sources.jsonl` (ignoré par git). Format des lignes comme `sources.jsonl` : `text`, `domain`, `attribution`, `id`, `split`. Les passages avec un « e » restant après contrôle sont écartés, pas corrigés.
2. **Split** : mêmes proportions 90/5/5 que l'existant (`split_of`), mais par **blocs de passages contigus** (~20 passages) attribués à train/val/test dans la proportion 18/1/1. Les passages voisins ne se retrouvent donc pas dans deux splits.
3. **`scripts/build_reverse.py pairs`**
   - Prompt enseignant inversé : « réécris en français courant, même sens, longueur comparable, aucun commentaire », même protocole JSON numéroté, lots de 10.
   - Une paire = `source` (réécriture de l'enseignant) et `target` (passage du livre). Écrite dans `data/processed/rewrites_reverse.jsonl`, `repairs: 0`, `origin: human_lipogram`.
   - Rejet côté enseignant seulement : réponse manquante, ou réécriture qui est elle-même un lipogramme (copie du texte du livre).
   - Reprenable, plafonné par `teacher.max_calls`, journal par `id`, comme `build_data.py pairs`.
4. **Filtre** : le filtre existant, inchangé (`rejection_reason`, via `build_data.py pairs --limit 0`). L'auteur emploie des noms et mots rares : les rejets `unknown_words` seront comptés et listés dans `rejected.jsonl`, sans assouplir le filtre dans ce travail.
5. **Garde-fou `repair`** : `repair_journal` ignore toute ligne d'`origin: human_lipogram`. Test à écrire : une cible de ce type, même rejetée, n'est jamais envoyée à l'enseignant ni modifiée.
6. **Domaine** : `lipogramme_humain`, pour pouvoir pondérer ou retirer ces paires à l'entraînement.

## Choix de l'assistant (à corriger)

- Noms génériques (`build_reverse.py`, `reverse_sources.jsonl`, `rewrites_reverse.jsonl`, domaine `lipogramme_humain`) : j'ai compris « pas le nom du livre dans le nom » comme valable pour les fichiers et le domaine. `attribution` reçoit le crédit complet (auteur, titre, année) en argument de la commande, jamais dans un fichier versionné : les fichiers générés sont locaux.
- Blocs de ~20 passages pour le split, 18/1/1 : écart avec « mêmes pourcentages » seulement si le nombre de blocs ne tombe pas juste.
- Seuil d'alerte OCR et liste d'exclusion des pages de garde : à fixer en voyant la sortie réelle de tesseract.
- Tests : un test de découpe et de recollage des césures, un test du garde-fou `repair`, un test que `rewrites_reverse.jsonl` est bien ignoré par git (`git check-ignore`).

## Laissé au réalisateur

Seuil de qualité OCR, taille exacte des blocs, texte exact du prompt inversé (à valider sur ~10 passages avant le lot complet), éventuel prétraitement d'image (binarisation, agrandissement) si tesseract lit mal à 173 ppi.
