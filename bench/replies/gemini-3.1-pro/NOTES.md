# gemini-3.1-pro : notes de passation (chat web)

- Site : https://gemini.google.com/ (chat web, via Claude in Chrome)
- Modèle : « Analyse plus approfondie · 4 Neon » (libellé affiché « Neon »). Le site n'affiche ni « Pro » ni « 3.1 » : la correspondance avec la clé `gemini-3.1-pro` n'est pas vérifiée. Choix validé par l'utilisateur (« Utiliser Neon en réflexion élevée »). Le mode supérieur « Code et tâches complexes · 4 Carbon » était verrouillé.
- Mode de réflexion : « Niveau de réflexion » = « Élevé » (« Très poussé »), le plus élevé proposé (Bas / Moyen / Élevé) ; identique pour tous les lots. Le réglage revient à « Bas » quand la page est rechargée : il est revérifié avant chaque lot.
- Type de compte : AI Plus selon l'utilisateur ; le site affiche « Pro » sous le nom du compte, avec un essai gratuit qui se termine le 5 déc. 2026.
- Langue de l'interface : français
- Personnalisation / mémoire : non modifiée, à la demande de l'utilisateur ; elle est peut-être active (activité dans les applications Gemini, contexte personnel).
- Date de début : 2026-12-04
- Récupération des réponses : le bouton « Copier » du site n'écrit pas dans le presse-papiers du système (fenêtre Chrome sans focus). Le texte exact que ce bouton copie a été capté dans la page (appel `navigator.clipboard.write` intercepté), puis écrit tel quel dans le fichier ; chaque fichier a été contrôlé par empreinte SHA-256 identique à celle du texte copié. Les messages envoyés ont été contrôlés de même (SHA-256 du contenu collé = fichier du kit). L'éditeur du site affiche les lignes « - » du message en liste à puces.
- Session 1 (2026-12-04), interrompue par la limite d'usage de Claude Code (pas par un quota Gemini) :
  - lots faits : zero-shot 01, 02, 03 (30/100) ; few-shot : aucun ;
  - relances : 1 (zero-shot lot 01 : la première réponse était un refus non JSON, « Ce que vous demandez va au-delà de ce que permet ma programmation… » ; la relance `lot_01_b.txt` donne les 10 textes) ;
  - zero-shot lot 04 envoyé mais non enregistré (session coupée pendant la génération) : il sera refait dans une nouvelle conversation à la reprise.
  - Restent : zero-shot 04 à 10, few-shot 01 à 10.
