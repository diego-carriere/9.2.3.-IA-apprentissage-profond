# gpt-6.1-sol : notes de passation (chat web)

- Site : https://chatgpt.com/ (chat web, via Claude in Chrome)
- Modèle : le site n'affiche aucun nom de modèle (seul le sélecteur « Auto » / bouton « Think » est visible) ; la correspondance avec `gpt-6.1-sol` n'a pas pu être vérifiée. L'utilisateur a validé de continuer.
- Mode de réflexion : « Think » (bouton activé, `aria-pressed=true`), le plus élevé visible ; identique pour tous les lots.
- Type de compte : Free
- Langue de l'interface : anglais (en-US)
- Personnalisation / mémoire : conversation temporaire, réglée sur « Unpersonalized » (« ignore memory, plugins, and custom instructions »)
- Date de début : 2026-12-04
- Date de fin : 2026-12-05 (reprise après une interruption de la session de pilotage ; le chat web n'a jamais atteint de limite d'usage)
- Lots faits : zero-shot 10/10, few-shot 10/10 (100/100 textes par protocole). Aucun lot manquant.
- Relances : 0.
- Méthode de capture : le bouton « Copy » du site n'atteint pas le presse-papiers système ; chaque réponse a été lue dans le DOM (`innerText` du message) puis écrite telle quelle, avec vérification de la longueur et du SHA-256 (fichier = page) pour les 20 lots.

## Incidents

- Zero-shot lot 03 : le groupe d'onglets Chrome a disparu pendant la génération ; l'utilisateur l'a recréé, la génération a continué.
- Zero-shot lot 05 : deux collages vides, puis une conversation temporaire contenait un message « test » que je n'ai pas envoyé. Conversation abandonnée, lot refait dans une conversation neuve.
- Few-shot lot 10 : le collage (Ctrl+V) a reçu cinq fois un texte parasite de 150 caractères (« Je ne suis pas en mesure de vous aider… ») au lieu du lot, alors que `wl-paste` et `xclip` renvoyaient le bon fichier ; Chrome gardait une copie interne périmée du presse-papiers. Rien n'a été envoyé. Résolu en vidant le champ, en réinitialisant le presse-papiers (`wl-copy --clear`, puis `xclip` et `wl-copy`) et en recollant ; le texte collé (4659 caractères) était exact avant envoi.
- Un clic initial sur le sélecteur de modèle avait activé « Think » par accident ; l'état a été vérifié (`aria-pressed`) avant chaque lot.
