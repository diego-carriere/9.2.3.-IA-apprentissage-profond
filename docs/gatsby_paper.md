# « Gatsby without the 'E' » : les choix des chercheurs

Balasubramanian et al., *Gatsby without the 'E': Creating Lipograms with LLMs*, IJCNLP-AACL 2025, [arXiv 2505.20501v2](https://arxiv.org/html/2505.20501v2) (v2 du 25 octobre 2025). Extraction faite le 2026-12-04, chaque chiffre relu sur la page HTML. Les citations courtes restent en anglais, entre guillemets. « Non précisé » signifie que l'article ne dit rien sur ce point. Ce que nous en tirons pour notre projet est dans `docs/gatsby_pistes.md`.

## 1. Tâche

- **Tâche** : « traduction » lipogrammatique, c'est-à-dire réécrire un texte anglais existant sans une lettre donnée, en gardant le sens. Ce n'est pas une génération libre.
- **Motivation** : un test de résistance des LLM sous une contrainte stylistique forte. Ils citent *Gadsby* (Wright, 1939), *La Disparition* (Perec, 1969) et l'Oulipo.
- **Lettre visée** : « e », la plus fréquente de l'anglais. L'expérience de la section 6 l'étend à chaque lettre et à des groupes de lettres.
- **Majuscules, ponctuation, chiffres, noms propres** : non précisé.
- **Critère de réussite** : aucun seuil binaire. L'article affirme « All of our methods achieved 100% adherence to the 'e'-less constraint », sans dire comment c'est vérifié (voir l'incohérence 1).

## 2. Données

- **Texte** : *The Great Gatsby* (Fitzgerald, 1925), choisi parce que c'est « a short (47,094 words) novel familiar to a broad readership », tombé dans le domaine public, et parce que son nom rappelle *Gadsby*. Édition et mode d'obtention : non précisé.
- **Unité** : le paragraphe, implicitement (« mean paragraph cosine similarity », « mistakes found in translating each source paragraph »). L'ablation et l'expérience des lettres portent sur « the first 200 paragraphs ».
- **Découpage en paragraphes, prétraitement** : non précisé.
- **Découpage entraînement / test** : aucun. Aucune évaluation sur des données mises de côté.
- **Données de fine-tuning** : PAWS (Zhang et al., 2019), « pairs of original and paraphrased texts ». Ce sont des paraphrases ordinaires, **pas des lipogrammes**. Variante et taille : non précisé.
- **Ressources** : WordNet (méthode des synonymes), LanguageTool, Proselint, SentenceTransformer.

## 3. Méthodes, dans l'ordre de l'article

### 3.1 Méthodes de référence

- **E-Delete** : supprime tous les « e » du texte, ce qui donne des mots mal formés (« youngr », « vulnrabl »).
- **Synonymes** : « Words were lemmatized and replaced with 'e'-free synonyms from WordNet. If no suitable synonym existed, the original word was retained with 'e's removed. » Outil de lemmatisation, choix parmi plusieurs synonymes, prise en compte de la catégorie grammaticale : non précisé.
- **GPT-4o** : réécriture demandée par prompt, « often fluent but may break constraints ». Texte du prompt, température, version : non précisé.

### 3.2 Méthodes avancées

- **Fine-tuning** sur PAWS. Pour Llama2 : « QLoRA … with 4-bit quantization and the SFTTrainer framework ». Llama3 utilise aussi QLoRA et le décodage contraint (section « LLM Selection »). Rang LoRA, taux d'apprentissage, époques, taille de batch, format du prompt : non précisé.
- **T5** : « the loss function was modified to include penalties for generating words with the letter 'e' and for maintaining high semantic similarity to the original text ». T5 utilise aussi « constrained beam search, named entity recognition (NER), and pronoun resolution ». Forme de la perte, poids, outils de NER : non précisé.
- **Beam search contraint** : « Tokens containing 'e' were filtered using a bad_words_ids list », avec **20 faisceaux** et une **interdiction de répéter tout groupe de 3 tokens** (« no-repeat n-gram size of 3 »). Le filtrage se fait au niveau des tokens. Traitement des majuscules et des tokens qui ne contiennent qu'un morceau de caractère : non précisé.
- **Multisélection** : « Our model generated multiple candidate translations selecting the one with the highest cosine similarity to the original. » Nombre de candidats, mode d'échantillonnage : non précisé. La mesure qui sert à choisir est aussi celle qui sert à noter (CS), ce que l'article ne discute pas.
- **Choix des modèles** : un encodeur-décodeur, **T5-small**, et deux décodeurs seuls, **Llama2-7b-chat-hf** et **Llama3-8b-Instruct**. GPT-4o sert de référence, sans fine-tuning. L'article ne dit pas quels composants chaque ligne du Tableau 2 utilise ; le pipeline complet n'est décrit que pour Llama3 (Tableau 3).
- **Post-traitement** : « Overlong outputs were truncated to remove irrelevant content. Punctuation was standardized, lengthy lists were trimmed, and empty paragraphs were eliminated […]. LanguageTool corrected grammatical errors, while Proselint […] polished the writing style and improved spacing. » Les critères, et le fait que les corrections de LanguageTool puissent réintroduire un « e », ne sont pas précisés.

## 4. Métriques

| Métrique | Définition dans l'article |
|---|---|
| e% | colonne du Tableau 2, **jamais définie** |
| CS | similarité cosinus calculée avec SentenceTransformer « paraphrase-MiniLM-L6-v2 », par paragraphe, puis moyennée. Pas de changement d'échelle. |
| OOV | « the percentage of words in the generated text that were not found in standard dictionaries ». Dictionnaire non précisé. Les noms propres comptent (35,56 % pour l'original). |
| GM | LanguageTool (Python) : « the average number of mistakes found in translating each source paragraph ». Aucune normalisation par la longueur. |
| RD | « TRank Readability Score ». Le sens de lecture (plus haut = plus facile ou plus difficile) n'est pas précisé. |

Aucune évaluation humaine, aucune perplexité, aucun écart-type, aucune répétition avec d'autres graines, aucun test statistique.

## 5. Ablation (Tableau 3)

Faite sur le modèle Llama3 complet, sur les 200 premiers paragraphes. On retire un composant à la fois, sauf la multisélection et le beam search, retirés **ensemble** :
- M : le modèle complet ;
- M–FT : sans fine-tuning ;
- M–(MS, BS) : sans multisélection ni beam search ;
- M–PS : sans post-traitement.

Le plus gros gain vient du fine-tuning (CS de 0,23 à 0,69), puis de la multisélection et du beam search (de 0,42 à 0,69).

## 6. Expérience sur d'autres lettres

- 200 premiers paragraphes, en interdisant chaque lettre seule, puis des groupes de voyelles, de consonnes et de lettres mêlées. La liste complète des groupes n'est pas donnée ; « AEIOU » apparaît au Tableau 4.
- Figure 2 (échelle logarithmique) et Figure 4 (échelle linéaire) : CS moyenne en fonction de la part de caractères exclus (selon leur fréquence en anglais).
- Résultats décrits :
  - interdire l'une des « 16 least frequent letters (up to letter 'u', with 3.6% frequency) » change peu la similarité ;
  - ensuite, « the cosine similarity decreases linearly with the exclusion fraction », jusqu'à environ 40 % de l'alphabet exclu, puis la similarité tombe au niveau du bruit ;
  - une voyelle seule n'est pas plus difficile qu'une consonne de même fréquence, mais plusieurs voyelles ensemble deviennent « more crippling ».
- Tableau 4 : une phrase de Gatsby traduite sans chaque lettre de A à Z, et sans AEIOU. Sans voyelles, il ne reste que la ponctuation.

## 7. Tableaux

**Tableau 2** (périmètre non précisé : roman entier ou 200 paragraphes) :

| Model | e% | CS | OOV | GM | RD |
|---|---|---|---|---|---|
| Original | 37.54 | 1.00 | 35.56 | 1.19 | -3.10 |
| E-Delete | 0.00 | 0.61 | 51.32 | 29.26 | -2.21 |
| Synonym | 0.00 | 0.67 | 40.21 | 24.85 | -2.78 |
| GPT-4o | 5.94 | 0.74 | 40.21 | 1.62 | -2.83 |
| T5 | 0.00 | 0.69 | 35.27 | 10.39 | -3.15 |
| Llama2 | 0.00 | 0.65 | 37.41 | 16.40 | -3.75 |
| Llama3 | 0.00 | 0.71 | 36.37 | 1.08 | -3.96 |

**Tableau 3** (ablation, Llama3, 200 premiers paragraphes) :

| Model | CS | OOV | GM | RD |
|---|---|---|---|---|
| M | 0.69 | 35.04 | 0.88 | -4.00 |
| M–FT | 0.23 | 63.17 | 26.47 | -2.21 |
| M–(MS, BS) | 0.42 | 35.74 | 0.93 | -3.62 |
| M–PS | 0.43 | 36.53 | 2.37 | -4.00 |

Figures 1 et 3 : histogrammes de CS (« better models have right-shift distributions ») et de GM (« left-shifted »). Leurs valeurs ne sont pas données dans le texte.

## 8. Exemples (Tableau 1, incipit de Gatsby)

| Méthode | Début de la sortie |
|---|---|
| Original | « In my younger and more vulnerable years my father gave me some advice… » |
| E-Delete | « In my youngr and mor vulnrabl yars my fathr gav m som… » |
| Synonym | « In my jr. and mor vulnrabl days my don afford m about… » |
| GPT-4o | « During my youth, at a time of fragility, my dad imparted wisdom… » |
| T5 | « I now, in my young, and my most old and as my… » |
| Llama2 | « In my youth and my most fragility , I got from my dad… » |
| Llama3 | « In my days of youth and fragility, it was my dad, who,… » |

L'annexe B donne les premières pages du roman traduites, sans dire par quel modèle. On y relève des noms propres abîmés (« Gatbsy », « Midus », « Macassas ») et quelques phrases incohérentes.

## 9. Conclusions et limites

- **Conclusion** : la traduction lipogrammatique montre que les LLM peuvent tenir une contrainte stricte en gardant la qualité. L'article se présente comme un « benchmark for future research in constrained text generation ».
- **Limites déclarées** :
  - « No reader is likely to prefer our lipogram over the classic original text » ;
  - anglais seulement ;
  - genre des pronoms et des personnages parfois incohérent ;
  - récit « somewhat disjointed and fragmented » d'un paragraphe à l'autre, puisque chaque paragraphe est traité seul.
- **Éthique** : aucune déclaration.
- **Travaux futurs** : pas de section dédiée.

## 10. Disponibilité

- **Code** : « Upon acceptance of this paper we will release our full lipogram translation and all associated data/code. » Aucun dépôt n'est publié. Nous ne pouvons donc rien exécuter.
- **Matériel, temps de calcul** : non précisé.
- **Réglages connus** : 20 faisceaux, no-repeat n-gram 3, QLoRA 4 bits. Les autres hyperparamètres ne sont pas donnés.

## 11. Incohérences relevées

1. « All of our methods achieved 100% adherence to the 'e'-less constraint », mais le Tableau 2 donne e% = 5,94 pour GPT-4o, et la section 3 dit de GPT-4o qu'il « may break constraints ». e% n'est défini nulle part.
2. La liste des contributions parle d'une « strikingly regular exponential decay » ; la section 5 dit que la similarité « decreases linearly », et la légende de la Figure 4 parle de « a consistent linear relationship ».
3. Le résumé parle d'exclure « up to 3.6% of the most common letters (up to the letter 'u') » ; la section 5, des « 16 least frequent letters (up to letter 'u', with 3.6% frequency) ». Lettres les plus fréquentes ou les moins fréquentes, fréquence individuelle ou cumulée : ce n'est pas clair.
4. Section 4.1 : « Excluding post-processing resulted in a marginal increase in the similarity score by 0.01 ». Or le Tableau 3 donne M = 0,69 et M–PS = 0,43, soit une baisse de 0,26. L'écart de 0,01 ne correspond qu'à la comparaison M–PS (0,43) contre M–(MS, BS) (0,42).
5. GM est un nombre moyen de fautes par paragraphe, mais la section 4.1 écrit « more grammatical mistakes (2.37%) ».
6. Le texte dit que la lisibilité est « worst for the E-Delete method […] best […] for the Llama3 method », ce qui suppose qu'une valeur basse est meilleure ; la section 4.1 écrit « readability difficulty increased to -2.21 ». Le sens de RD n'est jamais posé.
7. « Llama3 closely matches the original text in terms of grammatical correctness, followed by T5 and Llama2 » oublie GPT-4o, dont le GM (1,62) est bien plus proche de l'original (1,19) que celui de T5 (10,39).
8. « Llama3 produced the most faithful […] constrained translations », alors que GPT-4o a un CS supérieur (0,74 contre 0,71). Ce n'est vrai que parmi les méthodes qui respectent la contrainte, ce que la phrase ne dit pas.
9. Llama3 au Tableau 2 (0,71 / 36,37 / 1,08 / −3,96) ne correspond pas au modèle complet M du Tableau 3 (0,69 / 35,04 / 0,88 / −4,00). Le périmètre du Tableau 2 n'est pas indiqué.
10. Synonym et GPT-4o ont exactement le même OOV (40,21) : coïncidence ou erreur de recopie.
11. L'introduction veut « compare the performance of three different LLMs », mais le Tableau 2 compare quatre approches génératives (GPT-4o, T5, Llama2, Llama3).
12. La section 3 présente le Tableau 1 comme « a representative source paragraph », alors qu'il ne contient qu'une phrase.
