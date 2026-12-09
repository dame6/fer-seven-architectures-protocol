---
title: "Synthèse de l'article"
subtitle: "Sept architectures de reconnaissance d'expressions faciales sous un protocole commun : écarts avec les performances publiées, stabilité du classement et entraînement combiné"
---

*Dame BA, Marie NDIAYE, Mame Diarra SY — Université Assane Seck de Ziguinchor. Mise à jour du 5 décembre 2026, alignée sur la version finale de l'article (anglais : 6 pages ; français : 7 pages). Le détail des analyses est dans `RAPPORT_RESULTATS.docx`.*

# En quelques lignes

Les scores publiés en reconnaissance d'expressions faciales sont difficiles à comparer, car chaque article a ses données, ses poids de départ et sa façon de choisir le modèle final. Nous avons entraîné sept modèles dans des conditions communes, sans jamais choisir un modèle sur le test, sur FER2013, RAF-DB et une variante d'AffectNet.

- Les chiffres publiés sont rarement retrouvés.
- L'ordre des modèles reste presque le même d'un jeu à l'autre.
- Réunir les trois jeux n'apporte pas de bénéfice net quand les règles sont égales.
- Les jeux de données contiennent des problèmes (copies, source d'images) qui pèsent sur les scores.

# Protocole

7 architectures (EmoNeXt, ResMaskingNet, MSSTNet, ShuffViT-DFER, LOGO-Former, ResEmoteNet, FER-former), 3 jeux, 3 graines, entraînement par jeu et combiné : 84 entraînements, 126 résultats. Les poids sauvegardés ont ensuite été rechargés pour analyser les prédictions image par image. La règle de choix de l'époque n'est pas la même pour tous les modèles ; elle est décrite dans l'article.

# Résultats

## Performances, entraînement par jeu

**Accuracy (%) moyenne ± écart-type / F1 macro moyen (%).**

| Modèle | FER2013 | RAF-DB | AffectNet | Rang moyen |
|---|---|---|---|---|
| EmoNeXt | 72,5±0,5 / 71,2 | 87,6±0,05 / 81,1 | 72,0±0,7 / 68,6 | 1,00 |
| ResMaskingNet | 70,1±0,3 / 68,7 | 86,6±0,5 / 79,5 | 71,4±0,2 / 67,8 | 2,00 |
| MSSTNet | 67,8±0,2 / 65,4 | 84,5±0,6 / 76,1 | 69,0±0,2 / 65,1 | 3,33 |
| ShuffViT-DFER | 67,8±0,2 / 64,0 | 82,0±0,6 / 73,3 | 67,9±0,6 / 63,8 | 4,33 |
| LOGO-Former | 66,9±0,4 / 61,5 | 83,0±0,3 / 73,7 | 68,4±0,4 / 64,3 | 4,33 |
| ResEmoteNet | 60,3±0,5 / 58,4 | 78,9±0,2 / 69,7 | 62,7±0,3 / 57,4 | 6,00 |
| FER-former | 59,7±0,6 / 53,7 | 78,5±1,0 / 67,4 | 58,4±2,6 / 52,2 | 7,00 |

## RQ1 — Retrouve-t-on les chiffres publiés ?

| Modèle, jeu | Publié (%) | Obtenu (%) | Écart (pts) | Comparabilité |
|---|---|---|---|---|
| ResEmoteNet, RAF-DB | 94,76 | 78,9 ± 0,2 | −15,82 | partielle |
| ResEmoteNet, FER2013 | 79,79 | 61,3 | −18,49 | partielle |
| EmoNeXt, FER2013 | 73,34 | 72,6 ± 0,4 | −0,75 | partielle |
| ResMaskingNet, FER2013 | 74,14 | 71,2 | −2,95 | partielle |
| FER-former, RAF-DB | 91,30 | 78,5 ± 1,0 | −12,77 | faible |
| ResEmoteNet, AffectNet | 72,93 | 62,7 ± 0,3 | −10,27 | non |

Une seule valeur sur six est retrouvée à moins d'un point. Les écarts ne prouvent pas que les résultats d'origine soient faux : aucune de nos configurations ne reproduit exactement les leurs.

## RQ2 — Le classement est-il stable ?

Oui pour les grands groupes : EmoNeXt et ResMaskingNet en tête, MSSTNet, ShuffViT-DFER et LOGO-Former au milieu, ResEmoteNet et FER-former à la fin. Friedman p = 0,009, W de Kendall = 0,95. La structure résiste au rééchantillonnage des images de test (99,8 % des tirages pour les six modèles réévalués). Entre les deux premiers, la graine d'entraînement compte.

## RQ3 — Les modèles vidéo sur images fixes

Ils se classent de la troisième à la cinquième place ; le meilleur d'entre eux reste 3,0 à 4,7 points sous EmoNeXt. Avec deux modèles et des pseudo-clips sans mouvement, on ne conclut rien sur la modélisation temporelle.

## RQ4 — Faut-il réunir les jeux ?

| Modèle | FER2013 | RAF-DB | AffectNet (7 cl.) | Δ moyen | p (Holm) |
|---|---|---|---|---|---|
| EmoNeXt | +0,20 | −0,20 | +2,18 | +0,73 | 0,59 |
| ResMaskingNet | +0,19 | −0,54 | +1,43 | +0,36 | 0,59 |
| ResEmoteNet | +0,50 | −0,45 | +2,63 | +0,90 | 0,59 |
| FER-former | +0,84 | +1,47 | +7,52 | +3,27 | 0,078 |
| MSSTNet^a^ | +0,90 | +0,49 | +2,35 | +1,25 | 0,039 |
| ShuffViT-DFER^a^ | +1,22 | +1,99 | +2,27 | +1,82 | 0,027 |
| LOGO-Former^a^ | +0,79 | +1,98 | +2,56 | +1,78 | 0,027 |

^a^ L'entraînement combiné utilise aussi les images de validation.

À règles égales, pas de bénéfice net sur FER2013 et RAF-DB. Les trois gains significatifs le sont seulement en comptant AffectNet, où le modèle de référence a une classe de plus : en limitant ce modèle aux sept classes communes, environ la moitié du gain disparaît.

## Problèmes dans les données

- **Copies entre entraînement et test** : 7,9 % du test de FER2013 et 11,6 % de celui d'AffectNet ; les retirer fait baisser l'accuracy de 1,5 à 2,8 points.
- **Source des images (AffectNet)** : les images FFHQ ne sont, à l'entraînement, que des visages joyeux ou neutres. Au test, les modèles entraînés sur cette variante seule reconnaissent les surprises issues de FFHQ dans 6 % des cas au plus.

## Analyse par classe

![Matrice de confusion moyenne sur FER2013, sept modèles](article_ieee/fig/fig1_confusion_fr.png)

La joie est la mieux reconnue. Les principales confusions sont dégoût→colère et peur→tristesse sur FER2013, dégoût→neutre et peur→surprise sur RAF-DB. Les modèles diffèrent surtout sur le dégoût.

# Discussion

Pour ce panel et ces recettes, comparer les modèles sur un jeu donne à peu près le même ordre sur les autres, mais les valeurs absolues publiées restent le plus souvent hors d'atteinte. Pour trancher sur l'entraînement combiné, il faudrait les mêmes images par jeu, une seule règle de sélection et une référence AffectNet à sept classes. Un compte rendu devrait donner le F1 macro, les scores par classe, la règle de choix de l'époque, la procédure de test, la dispersion entre graines, et vérifier d'où viennent les images de chaque classe.

# Limites

1. Copies entre entraînement et test, laissées à l'entraînement.
2. Trois graines, découpages fixes, une seule configuration par architecture.
3. Variante d'AffectNet non comparable aux résultats officiels.
4. Implémentations différentes des articles et règles de sélection différentes.
5. Deux modèles absents (MIMIC, Latent-OFER) ; certaines traces manquantes (époques, poids, une matrice de confusion).

# Conclusion

Sans aucune sélection sur le test, les sept architectures se classent presque à l'identique sur les trois jeux. Une seule de six valeurs publiées est retrouvée à un point près. L'entraînement combiné n'apporte pas de gain démontrable à règles égales sur FER2013 et RAF-DB. Avant de comparer des modèles, il faut dédupliquer les données et vérifier les sources d'images.

# Reste à faire avant la soumission (au plus tard le 11 décembre 2026)

1. Ajouter le lien du dépôt de code à la place de la mention entre crochets.
2. Vérifier les adresses électroniques des auteurs.
3. Relecture par les trois auteurs.
4. Contrôle de plagiat.
5. Soumission sur EDAS (visée avant le 10 décembre).
