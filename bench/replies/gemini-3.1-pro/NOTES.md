# gemini-3.1-pro : notes de passation (chat web)

- Site : https://gemini.google.com/ (chat web, via Claude in Chrome), compte « Mokou » (/u/3).
- Modèle : « Analyse plus approfondie · 4 Neon » (libellé affiché « Neon »). Le site n'affiche ni « Pro » ni « 3.1 » : la correspondance avec la clé `gemini-3.1-pro` n'est pas vérifiée. Choix validé par l'utilisateur (« Utiliser Neon en réflexion élevée »). Le mode « Code et tâches complexes · 4 Carbon » était verrouillé, puis absent du sélecteur.
- Mode de réflexion (« Niveau de réflexion », choix Bas / Moyen / Élevé) :
  - zero-shot (lots 01 à 05) : « Élevé » (« Très poussé »), le plus élevé proposé ;
  - few-shot (lots 01 à 10) : « Moyen » (« Équilibré »), à la demande de l'utilisateur, après 4 refus consécutifs en « Élevé » (voir plus bas).
  - **Les deux protocoles n'ont donc pas le même réglage** : à prendre en compte dans toute comparaison zero-shot / few-shot pour ce modèle.
  - Le réglage revient à « Bas » quand la page est rechargée ; il a été vérifié avant chaque envoi.
- Type de compte : AI Plus selon l'utilisateur ; le site affiche « Pro » sous le nom du compte, avec un essai gratuit annoncé jusqu'au 5 déc. 2026.
- Langue de l'interface : français
- Personnalisation / mémoire : non modifiée, à la demande de l'utilisateur ; elle est peut-être active (activité dans les applications Gemini, contexte personnel).
- Dates : début 2026-12-04, fin 2026-12-05.

## Méthode
- Envoi : chaque message est le fichier du kit (ou la relance écrite par `parse`) sans modification. Le 4 déc., il a été collé par le presse-papiers ; à partir du 5 déc., le presse-papiers de Chrome restait périmé (fenêtre sans focus sous Wayland), donc le fichier a été chargé dans la page par un champ de fichier local, puis inséré par un événement « coller » simulé (même rendu que le collage). Dans les deux cas, l'empreinte SHA-256 du contenu de la zone de saisie a été comparée à celle du fichier avant l'envoi. L'éditeur du site affiche les lignes « - » en liste à puces.
- Réponses : le bouton « Copier » du site n'écrit pas dans le presse-papiers du système. Le texte exact que ce bouton copie a été capté dans la page (appel `navigator.clipboard.write` intercepté), puis écrit tel quel ; chaque fichier a une empreinte SHA-256 identique à celle du texte copié.

## Résultat (`parse`)
- zero-shot : 30/100 (lots 01, 02, 03 complets).
  - lot 01 : 1re réponse = refus non JSON (« Ce que vous demandez va au-delà de ce que permet ma programmation… ») ; la relance (`lot_01_b.txt`) donne les 10 textes.
  - lot 04 : un 1er envoi, le 4 déc., a fini sur « Une erreur s'est produite » sans réponse (rien d'enregistré) ; le 5 déc., nouvelle conversation : refus (« Je ne suis pas en mesure de vous aider, car je ne suis qu'un modèle de langage… »), relance refusée aussi (« Je ne suis pas programmé pour faire ce type de chose. ») : **10 textes manquants**.
  - lot 05 : refus, puis relance refusée : **10 textes manquants**.
  - lots 06 à 10 : **non passés** (l'utilisateur a demandé de passer aux lots few-shot).
- few-shot : 100/100 (10 lots, aucune relance).
- Relances : 3 (zero-shot 01, 04, 05).
