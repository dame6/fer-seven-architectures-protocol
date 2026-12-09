---
title: "Rapport de résultats — Étude comparative d'architectures de reconnaissance d'expressions faciales"
subtitle: "7 architectures, 3 jeux de données, 3 graines et un entraînement combiné — mis à jour le 5 décembre 2026, aligné sur la version finale de l'article"
---

# 1. L'essentiel

Les 84 entraînements prévus sont terminés (126 résultats, chaque modèle combiné étant évalué sur les trois jeux de test). Après la fin des entraînements, les poids sauvegardés ont été rechargés sur un second ordinateur pour obtenir une prédiction par image (réévaluation par inférence). MIMIC (perte NaN non élucidée) et Latent-OFER ne sont pas dans l'analyse.

1. **Les chiffres publiés sont rarement retrouvés (RQ1).** Nos accuracies sont de 0,75 à 18,5 points sous six valeurs publiées. Seul EmoNeXt sur FER2013 est à moins d'un point. Aucune comparaison n'est strictement à conditions égales.
2. **Le classement est presque le même sur les trois jeux (RQ2).** EmoNeXt et ResMaskingNet en tête, ResEmoteNet et FER-former à la fin ; seules les places 3 à 5 s'échangent (Friedman p = 0,009, W de Kendall = 0,95).
3. **Les modèles vidéo se classent au milieu (RQ3)**, de la troisième à la cinquième place. Deux modèles seulement : on ne conclut rien sur la famille.
4. **L'entraînement combiné n'apporte pas de bénéfice net à règles égales sur FER2013 et RAF-DB (RQ4).** Les trois modèles qui progressent régulièrement avaient aussi vu les images de validation, et leurs gains ne sont significatifs qu'en comptant AffectNet.
5. **Les données pèsent sur les scores.** Les copies exactes entre entraînement et test ajoutent 1,5 à 2,8 points sur FER2013 et AffectNet. Dans la variante d'AffectNet, la source des images (FFHQ) est confondue avec l'expression.

# 2. Données, protocole et cadre statistique

## 2.1 Jeux de données

| Jeu | Entraînement | Test | Remarque |
|---|---|---|---|
| FER2013 | 28 709 | 7 178 (PublicTest + PrivateTest, 3 589 chacun) | 48×48, niveaux de gris |
| RAF-DB (base) | 12 271 | 3 068 | 7 classes |
| Variante Kaggle d'AffectNet | 16 108 | 14 518 | 8 classes, 96×96 ; distribution officielle non obtenue |

## 2.2 Entraînement et sélection de l'époque

Graines 2001, 2002, 2003 ; 7 × 3 × 4 = 84 entraînements. Les données de test n'ont jamais servi à choisir une époque, mais **la règle de sélection n'est pas la même partout** :

| Modèle | Entraînement par jeu | Entraînement combiné |
|---|---|---|
| EmoNeXt | meilleure époque de validation (test à dix recadrages) | 10 % mis de côté ; scores enregistrés calculés avec les poids moyennés de la dernière époque (anomalie découverte à la réévaluation) |
| ResMaskingNet, ResEmoteNet | meilleure époque de validation | 10 % mis de côté, meilleure époque |
| MSSTNet, ShuffViT-DFER, LOGO-Former | meilleure époque de validation | toutes les images fusionnées, dernière époque |
| FER-former | toutes les images, dernière époque | toutes les images, dernière époque |

La validation, quand elle existe, est un dixième du dossier d'entraînement tiré une fois (graine 2001) ; le tirage est stratifié sauf pour ResMaskingNet. Entraînements sur iMac M3 (8 Go, back-end MPS) du 1ᵉʳ octobre au 16 novembre 2026, avec quinze coupures de courant reprises par point de reprise.

## 2.3 Réévaluation par inférence

Sur un PC sans carte graphique (PyTorch 2.5.1) : trois graines d'EmoNeXt, graine 2003 de ResMaskingNet, ResEmoteNet, MSSTNet, ShuffViT-DFER et LOGO-Former (pas de poids combinés pour MSSTNet), aucun poids pour FER-former. Pour les cinq modèles autres qu'EmoNeXt, les résultats enregistrés sont reproduits exactement ; EmoNeXt à dix recadrages diffère sur 5 ou 6 images de FER2013 sur 7 178 (détail : `analyse/reevaluation/controle.md`).

## 2.4 Statistiques

- Moyenne ± écart-type sur les graines ; accuracy et F1 macro.
- RQ1 : écart à la valeur publiée, intervalle de Student à 95 % ; « retrouvée » si l'écart moyen est inférieur à un point.
- RQ2 : Spearman, Friedman (3 blocs-jeux, puis 9 blocs jeu × graine non indépendants), Wilcoxon deux à deux avec Holm, McNemar exact à la graine 2003 (Holm sur 45 tests).
- RQ3 : une valeur par modèle, Mann-Whitney exact (p minimal possible : 0,095).
- RQ4 : Wilcoxon sur 9 différences appariées par modèle, Holm sur 7 modèles ; McNemar sur FER2013 et RAF-DB.
- Rééchantillonnage des images de test (100 000 tirages) : il mesure le hasard du test, pas la variation entre entraînements.

Les analyses issues de la réévaluation ont été décidées après avoir vu des résultats ; elles sont signalées comme telles dans l'article.

# 3. Performances

## 3.1 Accuracy (%), moyenne ± écart-type (n = 3), résultats enregistrés

{{TABLE_ACC}}

EmoNeXt « par jeu » est testé avec dix recadrages ; les autres modèles, et EmoNeXt combiné, avec un seul. AffectNet : 8 classes par jeu, 7 en combiné (voir section 7).

## 3.2 F1 macro (%), moyenne ± écart-type (n = 3)

{{TABLE_F1}}

![Accuracy par modèle et par jeu, entraînement par jeu et combiné (valeurs enregistrées)](analyse/sorties/accuracy_par_modele.png)

## 3.3 EmoNeXt avec un seul recadrage

| Jeu | Dix recadrages (acc / F1) | Un recadrage (acc / F1) | ResMaskingNet (acc / F1) |
|---|---|---|---|
| FER2013 | 72,45 / 71,21 | 72,18 / 70,87 | 70,06 / 68,67 |
| RAF-DB | 87,57 / 81,06 | 87,44 / 80,67 | 86,56 / 79,55 |
| AffectNet | 72,01 / 68,55 | 71,73 / 68,23 | 71,41 / 67,80 |

Les dix recadrages valent 0,1 à 0,3 point ; les rangs et les statistiques de Friedman ne changent pas.

## 3.4 Incertitude due au tirage des images de test

Six modèles, graine 2003, un recadrage. Demi-largeur de l'intervalle à 95 % : 1,04 à 1,13 point sur FER2013, 1,17 à 1,45 sur RAF-DB, 0,73 à 0,79 sur AffectNet, environ 1,5 sur PrivateTest seul. C'est au moins autant que la plupart des écarts-types entre graines.

# 4. RQ1 — Valeurs publiées et obtenues

| Modèle, jeu | Publié (%) | Obtenu (%) | Écart (pts) | Comparabilité |
|---|---|---|---|---|
| ResEmoteNet, RAF-DB | 94,76 | 78,9 ± 0,2 | −15,82 | partielle |
| ResEmoteNet, FER2013 | 79,79 | 61,3 (graine 2003) | −18,49 | partielle |
| EmoNeXt, FER2013 | 73,34 | 72,6 ± 0,4 | −0,75 | partielle |
| ResMaskingNet, FER2013 | 74,14 | 71,2 (graine 2003) | −2,95 | partielle |
| FER-former, RAF-DB | 91,30 | 78,5 ± 1,0 | −12,77 | faible |
| ResEmoteNet, AffectNet | 72,93 | 62,7 ± 0,3 | −10,27 | non |

Sur FER2013, la comparaison porte sur PrivateTest : les effectifs par classe imprimés pour EmoNeXt sont ceux de PrivateTest dans notre copie.

## 4.1 PublicTest et PrivateTest

| Modèle | Test complet | PublicTest | PrivateTest |
|---|---|---|---|
| EmoNeXt (3 graines) | 72,43 | 72,26 | 72,59 |
| ResMaskingNet | 70,12 | 69,04 | 71,19 |
| MSSTNet | 68,04 | 67,40 | 68,68 |
| ShuffViT-DFER | 67,99 | 67,07 | 68,90 |
| LOGO-Former | 67,19 | 67,07 | 67,32 |
| ResEmoteNet | 60,80 | 60,30 | 61,30 |

## 4.2 Lecture

- EmoNeXt est la seule valeur retrouvée. L'intervalle de l'écart (−1,8 à +0,3) contient zéro mais dépasse un point : trois graines n'établissent pas l'équivalence.
- ResEmoteNet : notre entraînement utilise 90 % des images et un taux d'apprentissage constant, contrairement à l'article d'origine. Sur FER2013, la description publiée ne permet pas d'expliquer l'écart.
- FER-former : ni les poids IR-50 pré-entraînés sur des visages, ni l'encodeur de texte pré-entraîné ; effectif d'entraînement RAF-DB annoncé différent (12 771 contre 12 271).
- AffectNet : pas comparable (autre version du jeu).
- L'origine des écarts reste ouverte. Le choix de l'époque sur le test dans les travaux d'origine n'est établi par aucun de nos éléments.

# 5. RQ2 — Stabilité du classement

{{TABLE_RANGS}}

Spearman : 0,89 entre FER2013 et chacun des deux autres jeux, 1,00 entre RAF-DB et AffectNet. Friedman : χ² = 17,1 sur 3 blocs (p = 0,009, W = 0,95) ; χ² = 51,7 sur 9 blocs (p = 2·10⁻⁹, W = 0,96).

## 5.1 Comparaisons deux à deux sur 9 blocs

{{TABLE_WILCOXON}}

17 paires sur 21 gardent le même vainqueur dans les 9 blocs, mais aucun Wilcoxon corrigé n'est significatif (plus petite valeur atteignable : 0,082). Le t apparié figure à titre indicatif : les blocs ne sont pas indépendants.

## 5.2 McNemar (graine 2003)

38 comparaisons sur 45 sont significatives après Holm. Exceptions : les trois paires du groupe central sur FER2013, MSSTNet et LOGO-Former sur AffectNet, ShuffViT-DFER et LOGO-Former sur RAF-DB, EmoNeXt et ResMaskingNet sur RAF-DB et sur AffectNet.

## 5.3 Rééchantillonnage du test

| Jeu | Deux premiers conservés | ResEmoteNet dernier (sur six) | EmoNeXt devant ResMaskingNet | Ordre complet identique |
|---|---|---|---|---|
| FER2013 | 100 % | 100 % | 100 % | 48,5 % |
| RAF-DB | 99,8 % | 100 % | 84,2 % | 66,1 % |
| AffectNet | 100 % | 100 % | 19,8 % | 71,9 % |

La structure « 2 en tête, 3 au milieu, ResEmoteNet dernier » tient sur les trois jeux à la fois dans 99,8 % des tirages. W de Kendall (six modèles, graine 2003) : 0,95, intervalle 0,87 à 0,97.

## 5.4 La graine d'EmoNeXt compte entre les deux premiers

| Graine d'EmoNeXt | EmoNeXt devant ResMaskingNet : FER2013 / RAF-DB / AffectNet | McNemar significatives sur 45 | AffectNet sans copies exactes : écart / p corrigé |
|---|---|---|---|
| 2001 | 100 % / 88,3 % / 99,8 % | 39 | +0,73 / 0,19 |
| 2002 | 100 % / 60,0 % / 95,0 % | 38 | +0,56 / 0,63 |
| 2003 | 100 % / 84,2 % / 19,8 % | 38 | +1,15 / 0,004 |

L'ordre reflète aussi le pré-entraînement (les deux modèles à poids aléatoires ferment la marche) ; architecture et pré-entraînement varient ensemble, ce n'est qu'une observation.

# 6. RQ3 — Modèles vidéo sur pseudo-clips

| Jeu | Moyenne des 2 modèles vidéo | Moyenne des 5 modèles statiques | Écart | Meilleur vidéo − meilleur statique | p (Mann-Whitney, une valeur par modèle) |
|---|---|---|---|---|---|
| FER2013 | 67,35 | 66,06 | +1,29 | −4,69 | 0,86 |
| RAF-DB | 83,72 | 82,72 | +1,00 | −3,11 | 0,86 |
| AffectNet | 68,73 | 66,48 | +2,24 | −2,98 | 0,86 |

Avec un seul recadrage pour EmoNeXt, le meilleur statique garde 2,7 à 4,4 points d'avance. La moyenne statique est tirée vers le bas par les deux réseaux initialisés au hasard. Aucun ResNet-18 statique au même pré-entraînement n'a servi de référence, et les pseudo-clips ne contiennent aucun mouvement.

# 7. RQ4 — Entraînement combiné contre entraînement par jeu

## 7.1 Gains (points)

| Modèle | FER2013 | RAF-DB | AffectNet (7 cl.) | Δ moyen | p | p (Holm) |
|---|---|---|---|---|---|---|
| EmoNeXt^a^ | +0,20 | −0,20 | +2,18 | +0,73 | 0,20 | 0,59 |
| ResMaskingNet | +0,19 | −0,54 | +1,43 | +0,36 | 0,31 | 0,59 |
| ResEmoteNet | +0,50 | −0,45 | +2,63 | +0,90 | 0,25 | 0,59 |
| FER-former | +0,84 | +1,47 | +7,52 | +3,27 | 0,020 | 0,078 |
| MSSTNet^b^ | +0,90 | +0,49 | +2,35 | +1,25 | 0,008 | 0,039 |
| ShuffViT-DFER^b^ | +1,22 | +1,99 | +2,27 | +1,82 | 0,004 | 0,027 |
| LOGO-Former^b^ | +0,79 | +1,98 | +2,56 | +1,78 | 0,004 | 0,027 |

^a^ Réévaluation : un recadrage et meilleure époque de validation des deux côtés (valeurs enregistrées : +0,51 en moyenne). ^b^ L'entraînement combiné utilise aussi les images réservées à la validation.

![Gains de l'entraînement combiné (valeurs enregistrées, EmoNeXt non réévalué)](analyse/sorties/RQ4_gains.png)

## 7.2 Par règle de sélection, FER2013 et RAF-DB

| Groupe | Gain moyen | Différences positives | Wilcoxon regroupé (indicatif) |
|---|---|---|---|
| 4 modèles à règle identique | +0,25 | 12 / 24 | p = 0,56 |
| 3 modèles avec images de validation | +1,23 | 17 / 18 | p = 2·10⁻⁵ |

Ces trois modèles ont vu environ 11 % d'images en plus de chaque jeu et sont aussi ceux à petits réseaux ImageNet : leur gain ne peut pas être attribué à la seule fusion.

## 7.3 Avec et sans AffectNet

| Modèle | p (Holm), 9 différences | Gain FER2013 + RAF-DB | p (Holm), 6 différences |
|---|---|---|---|
| EmoNeXt | 0,59 | +0,00 | 1,00 |
| ResMaskingNet | 0,59 | −0,18 | 1,00 |
| MSSTNet | 0,039 | +0,69 | 0,31 |
| ShuffViT-DFER | 0,027 | +1,60 | 0,22 |
| LOGO-Former | 0,027 | +1,39 | 0,22 |
| ResEmoteNet | 0,59 | +0,03 | 1,00 |
| FER-former | 0,078 | +1,15 | 0,63 |

Avec six différences et sept tests, la plus petite valeur corrigée atteignable est 0,22.

## 7.4 McNemar, graines et rééchantillonnage

- McNemar (FER2013 et RAF-DB) : aucune des dix comparaisons des modèles à règle identique aux poids conservés n'est significative ; deux des quatre autres le sont (ShuffViT-DFER sur FER2013, +1,4 ; LOGO-Former sur RAF-DB, +2,8).
- Trois modèles à règle identique (EmoNeXt, ResMaskingNet, ResEmoteNet) : −0,05 en moyenne sur trois graines, mais +0,33, −0,09 et −0,40 selon la graine ; à la graine 2003, −0,37 (intervalle à 95 % : −0,81 à +0,07).
- ShuffViT-DFER et LOGO-Former : +1,49 (1,40 à 1,59 selon la graine). FER-former : +1,15 (−0,21 à +2,40).

## 7.5 AffectNet à classes égales

Le modèle à 8 classes est limité aux 7 classes communes au moment du test (graine 2003, trois graines pour EmoNeXt).

| Modèle | Gain (8 sorties) | Gain (limité à 7) | Sans les copies avec le jeu combiné |
|---|---|---|---|
| EmoNeXt | +2,18 | +0,86 | +0,20 |
| ResMaskingNet | +1,64 | +0,41 | +0,56 |
| MSSTNet | +2,75 | +1,69 | sans objet |
| ShuffViT-DFER | +2,30 | +1,16 | +1,11 |
| LOGO-Former | +2,69 | +1,89 | +2,22 |
| ResEmoteNet | +2,67 | +1,43 | +0,20 |

Environ la moitié du gain vient de la correspondance des classes. Écarter les 713 images FFHQ déplace ces gains de 0,2 point au plus. FER-former n'a pas pu être vérifié.

# 8. Doublons entre entraînement et test

Aucun doublon exact entre jeux. À l'intérieur des jeux, une copie exacte existe dans l'entraînement pour 7,9 % des images de test de FER2013 et 11,6 % de celles d'AffectNet (quasi-doublons : 10,3 % et 13,7 % ; RAF-DB : 0 % et 1,2 %). Effet mesuré sur les modèles entraînés par jeu (copies exactes ; EmoNeXt : trois graines, autres : graine 2003) :

| Modèle | FER2013 : complet → sans copies | AffectNet : complet → sans copies |
|---|---|---|
| EmoNeXt | 72,43 → 70,58 | 71,73 → 69,46 |
| ResMaskingNet | 70,12 → 68,11 | 71,36 → 68,64 |
| MSSTNet | 68,04 → 66,10 | 68,80 → 66,36 |
| ShuffViT-DFER | 67,99 → 66,44 | 67,27 → 64,86 |
| LOGO-Former | 67,19 → 65,54 | 68,42 → 66,11 |
| ResEmoteNet | 60,80 → 57,97 | 62,72 → 60,38 |

La baisse est de 1,5 à 2,8 points sur FER2013 et de 2,3 à 2,7 sur AffectNet ; sur RAF-DB (quasi-doublons), 0,2 au plus. Les copies exactes sont classées correctement à 80 à 94 %. Le F1 macro baisse de 3,2 à 4,6 points sur FER2013 et varie de moins d'un point sur AffectNet. L'ordre bouge à peine. Les copies sont restées à l'entraînement.

# 9. Source des images dans la variante d'AffectNet

À l'entraînement, les images FFHQ n'apparaissent que dans *joie* (98 % du dossier) et *neutre* (95 %). Au test, elles forment la totalité de ces deux classes (5 072 images, 35 % du test) et 713 autres images FFHQ sont étiquetées *surprise* (574), *mépris* (92) ou *dégoût* (47).

| Modèle (graine) | Surprise FFHQ reconnue | Autre surprise reconnue | Accuracy : tout → sans les 713 |
|---|---|---|---|
| EmoNeXt (2001) | 3,8 % | 67,6 % | 72,21 → 75,76 |
| EmoNeXt (2002) | 5,6 % | 67,0 % | 71,87 → 75,34 |
| EmoNeXt (2003) | 2,8 % | 70,5 % | 71,10 → 74,65 |
| ResMaskingNet | 0,7 % | 69,3 % | 71,36 → 75,01 |
| MSSTNet | 0,3 % | 61,1 % | 68,80 → 72,34 |
| ShuffViT-DFER | 0,0 % | 66,8 % | 67,27 → 70,74 |
| LOGO-Former | 0,3 % | 60,8 % | 68,42 → 71,94 |
| ResEmoteNet | 2,4 % | 52,7 % | 62,72 → 65,85 |

L'accuracy est de 90,7 à 94,4 % sur *joie* et *neutre*, de 40,8 à 60,0 % sur les six autres classes. Les modèles semblent s'appuyer sur la source ; sans réannotation, des erreurs d'étiquetage ne sont pas exclues.

**Contrôle complémentaire (non repris dans l'article).** Les six modèles entraînés sur RAF-DB, qui n'ont jamais vu FFHQ, reconnaissent 66,0 à 80,3 % des surprises FFHQ contre 45,5 à 64,1 % des autres, et les prennent moins souvent pour *neutre* ou *joie* (3,7 à 14,3 % contre 15,8 à 29,1 %). Cela ne va pas dans le sens d'étiquettes erronées. Les modèles entraînés sur FER2013 ne permettent pas de conclure ; le dégoût FFHQ (47 images) est à lire avec prudence. Détail : `analyse/reevaluation/controle_ffhq.md`.

# 10. Analyse par classe

![FER2013](analyse/sorties/confusion_FER2013.png)

![RAF-DB](analyse/sorties/confusion_RAF-DB.png)

![AffectNet](analyse/sorties/confusion_AffectNet.png)

## 10.1 F1 par classe (%), entraînement par jeu

{{TABLE_F1CLASSE}}

## 10.2 Confusions dominantes (moyenne des 7 modèles)

{{TABLE_CONFUSIONS}}

La joie est la classe la mieux reconnue (F1 de 80 à 95 %) ; la peur a le F1 moyen le plus faible sur FER2013 (48 %). Les modèles diffèrent surtout sur le dégoût (F1 de 32 à 72 % sur FER2013). La confusion surprise→neutre sur AffectNet est surtout un effet de source : sans les images FFHQ, elle tombe sous 1 % dans les six modèles réévalués.

# 11. Convergence

{{TABLE_CONV}}

L'époque retenue n'est enregistrée que pour MSSTNet, ShuffViT-DFER et LOGO-Former. Pour les quatre autres modèles, un sous-entraînement ne peut pas être exclu.

# 12. Ce que l'étude permet de dire, et ses limites

**Solide.** Le même regroupement des modèles sur trois jeux ; la présence de copies entre entraînement et test et leur effet mesuré ; la confusion entre source et expression dans la variante d'AffectNet.

**Non établi.** La cause des écarts aux articles ; un bénéfice de l'entraînement combiné à règles égales ; une supériorité des modèles vidéo ou statiques ; l'ordre à l'intérieur des groupes, en particulier entre les deux premiers.

**Limites.**

1. Les copies sont restées à l'entraînement ; leur effet est mesuré au test seulement.
2. Trois graines et des découpages fixes : la variabilité est sous-estimée. Entraînement non déterministe, une seule configuration par architecture.
3. La variante d'AffectNet lie une source à deux classes, suit son propre découpage et n'est pas comparable aux résultats officiels.
4. Écarts aux articles dans les implémentations, règles de sélection différentes, validation non stratifiée de ResMaskingNet ; quatre modèles réimplémentés ; versions des dépôts externes non consignées.
5. MIMIC et Latent-OFER absents ; époque retenue manquante pour quatre modèles ; poids d'une seule graine pour cinq modèles et aucun pour FER-former ; pas de matrice de confusion pour LOGO-Former combiné.

**Points qu'un relecteur pourrait soulever.** L'écart de ResEmoteNet sur RAF-DB ; une seule configuration par modèle ; les règles de sélection différentes en entraînement combiné ; les copies laissées à l'entraînement.

# 13. Fichiers et reproductibilité

- Article : `ARTICLE_IEEE_EN.docx` et `ARTICLE_IEEE_FR.docx` (sources dans `article_ieee/`).
- Résultats bruts : `results/*.json` (126 fichiers). Tableaux et figures : `analyse/analyse_resultats.py`, sorties dans `analyse/sorties/`.
- Réévaluation : `analyse/reevaluation/` (`eval.py`, `analyser.py`, `mcnemar.py`, `bootstrap.py`, `sources.py`, `controle_conclusions.py`, `controle_ffhq.py` et leurs sorties).
- Audit des doublons : `analyse/audit_doublons.py`, `analyse/audit_doublons_exacts.py`.
- Modifications et justifications : `JOURNAL_MODIFICATIONS.md`, `JUSTIFICATION_HYPERPARAMETRES.md`, Annexe A du protocole.
- Environnement d'entraînement : `requirements-fer.txt`.
