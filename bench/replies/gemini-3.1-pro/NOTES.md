# gemini-3.1-pro : notes de passation (chat web)

- Site : https://gemini.google.com/ (chat web, via Claude in Chrome), compte « Mokou » (/u/3).
- Modèle : « Analyse plus approfondie · 4 Neon » (libellé affiché « Neon »). Le site n'affiche ni « Pro » ni « 3.1 » : la correspondance avec la clé `gemini-3.1-pro` n'est pas vérifiée. Choix validé par l'utilisateur (« Utiliser Neon en réflexion élevée »). Le mode « Code et tâches complexes · 4 Carbon » était verrouillé, puis absent du sélecteur.
- Mode de réflexion (« Niveau de réflexion », choix Bas / Moyen / Élevé) :
  - zero-shot lots 01, 02, 03 : « Élevé » (« Très poussé »), le plus élevé proposé ;
  - zero-shot lots 04 à 10 et few-shot lots 01 à 10 : « Moyen » (« Équilibré »), à la demande de l'utilisateur, après 4 refus consécutifs en « Élevé » (voir plus bas).
  - **Le réglage n'est donc pas le même pour tous les lots** : à prendre en compte dans toute comparaison zero-shot / few-shot pour ce modèle.
  - Le réglage revient à « Bas » quand la page est rechargée ; il a été vérifié avant chaque envoi.
- Type de compte : AI Plus selon l'utilisateur ; le site affiche « Pro » sous le nom du compte, avec un essai gratuit annoncé jusqu'au 5 déc. 2026.
- Langue de l'interface : français
- Personnalisation / mémoire : non modifiée, à la demande de l'utilisateur ; elle est peut-être active (activité dans les applications Gemini, contexte personnel).
- Dates : début 2026-12-04, fin 2026-12-05.

## Méthode
- Envoi : chaque message est le fichier du kit (ou la relance écrite par `parse`) sans modification. Le 4 déc., il a été collé par le presse-papiers ; à partir du 5 déc., le presse-papiers de Chrome restait périmé (fenêtre sans focus sous Wayland), donc le fichier a été chargé dans la page par un champ de fichier local, puis inséré par un événement « coller » simulé (même rendu que le collage). Dans les deux cas, l'empreinte SHA-256 du contenu de la zone de saisie a été comparée à celle du fichier avant l'envoi. L'éditeur du site affiche les lignes « - » en liste à puces.
- Réponses : le bouton « Copier » du site n'écrit pas dans le presse-papiers du système. Le texte exact que ce bouton copie a été capté dans la page (appel `navigator.clipboard.write` intercepté), puis écrit tel quel ; chaque fichier a une empreinte SHA-256 identique à celle du texte copié.

## Résultat (`parse`)
- zero-shot : 100/100 (10 lots complets).
  - lot 01 : 1re réponse = refus non JSON (« Ce que vous demandez va au-delà de ce que permet ma programmation… ») ; la relance (`lot_01_b.txt`) donne les 10 textes.
  - lots 04 et 05, essais en « Élevé » (5 déc.) : pour chacun, refus non JSON puis relance refusée (« Je ne suis pas en mesure de vous aider, car je ne suis qu'un modèle de langage… », « Je ne suis pas programmé pour faire ce type de chose. », « Ce que vous demandez va au-delà de ce que permet ma programmation… »). Le lot 04 avait aussi eu, le 4 déc., un envoi terminé sur « Une erreur s'est produite » sans réponse. Ces réponses brutes restent dans l'historique git (commit 5455f13).
  - lots 04 et 05, refaits le 5 déc. à la demande de l'utilisateur, en « Moyen », dans une nouvelle conversation chacun : 10 textes chacun du premier coup, sans relance ; `lot_04.txt` / `lot_05.txt` remplacent les refus, `lot_04_b.txt` / `lot_05_b.txt` sont supprimés.
  - lots 06 à 10 : d'abord non passés (l'utilisateur avait demandé de passer aux lots few-shot), puis passés le 5 déc. à sa demande, en « Moyen », une nouvelle conversation par lot : 10 textes chacun du premier coup, sans relance.
- few-shot : 100/100 (10 lots, aucune relance).
- Relances : 3 (zero-shot 01, puis 04 et 05 lors des essais en « Élevé » remplacés ensuite).
