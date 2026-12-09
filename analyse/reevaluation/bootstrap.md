# Incertitude de test par bootstrap apparié (analyse postérieure aux résultats)

100000 tirages, générateur numpy initialisé à 2026. Six modèles, graine 2003, un seul recadrage.

## 1. Accuracy et intervalle à 95 % (test complet)

| Jeu | n | Modèle | Accuracy | IC 95 % | Demi-largeur |
|---|---|---|---|---|---|
| FER2013 | 7178 | EmoNeXt | 71.79 | [70.74 ; 72.82] | 1.04 |
| FER2013 | 7178 | ResMaskingNet | 70.12 | [69.07 ; 71.18] | 1.05 |
| FER2013 | 7178 | MSSTNet | 68.04 | [66.95 ; 69.11] | 1.08 |
| FER2013 | 7178 | ShuffViT-DFER | 67.99 | [66.91 ; 69.06] | 1.07 |
| FER2013 | 7178 | LOGO-Former | 67.19 | [66.10 ; 68.28] | 1.09 |
| FER2013 | 7178 | ResEmoteNet | 60.80 | [59.67 ; 61.93] | 1.13 |
| RAF-DB | 3068 | EmoNeXt | 87.55 | [86.38 ; 88.72] | 1.17 |
| RAF-DB | 3068 | ResMaskingNet | 86.96 | [85.76 ; 88.14] | 1.19 |
| RAF-DB | 3068 | MSSTNet | 85.17 | [83.90 ; 86.41] | 1.25 |
| RAF-DB | 3068 | ShuffViT-DFER | 82.04 | [80.67 ; 83.38] | 1.35 |
| RAF-DB | 3068 | LOGO-Former | 82.59 | [81.26 ; 83.93] | 1.34 |
| RAF-DB | 3068 | ResEmoteNet | 78.72 | [77.25 ; 80.15] | 1.45 |
| AffectNet | 14518 | EmoNeXt | 71.10 | [70.36 ; 71.83] | 0.74 |
| AffectNet | 14518 | ResMaskingNet | 71.36 | [70.63 ; 72.10] | 0.73 |
| AffectNet | 14518 | MSSTNet | 68.80 | [68.05 ; 69.56] | 0.75 |
| AffectNet | 14518 | ShuffViT-DFER | 67.27 | [66.50 ; 68.04] | 0.77 |
| AffectNet | 14518 | LOGO-Former | 68.42 | [67.66 ; 69.18] | 0.76 |
| AffectNet | 14518 | ResEmoteNet | 62.72 | [61.93 ; 63.51] | 0.79 |

- FER2013 : demi-largeur de 1.04 à 1.13 point
- RAF-DB : demi-largeur de 1.17 à 1.45 point
- AffectNet : demi-largeur de 0.73 à 0.79 point

PrivateTest seul (3589 images) :
- EmoNeXt : 72.44 [70.99 ; 73.89], demi-largeur 1.45
- ResMaskingNet : 71.19 [69.69 ; 72.67], demi-largeur 1.49
- MSSTNet : 68.68 [67.15 ; 70.19], demi-largeur 1.52
- ShuffViT-DFER : 68.90 [67.37 ; 70.41], demi-largeur 1.52
- LOGO-Former : 67.32 [65.78 ; 68.85], demi-largeur 1.53
- ResEmoteNet : 61.30 [59.71 ; 62.89], demi-largeur 1.59

## 2. Stabilité du classement quand les images de test sont retirées au sort

W de Kendall (six modèles, graine 2003) observé : 0.949 ; intervalle à 95 % [0.873 ; 0.975] ; minimum 0.806

| Jeu | EmoNeXt et ResMaskingNet aux deux premières places | ResEmoteNet dernier (sur six) | Trois modèles médians aux places 3 à 5 | EmoNeXt devant ResMaskingNet | Ordre complet identique à l'ordre observé |
|---|---|---|---|---|---|
| FER2013 | 100.00 % | 100.00 % | 100.00 % | 100.0 % | 48.5 % |
| RAF-DB | 99.78 % | 100.00 % | 99.78 % | 84.2 % | 66.1 % |
| AffectNet | 100.00 % | 100.00 % | 100.00 % | 19.8 % | 71.9 % |

Structure en trois groupes (2 en tête, 3 au milieu, ResEmoteNet dernier) conservée sur les trois jeux à la fois : 99.78 % des tirages.

## 3. RQ4 : gain du modèle combiné, intervalle à 95 % (FER2013 et RAF-DB)

| Modèle | Règle de sélection | Jeu | Graines | Gain (pts) | IC 95 % |
|---|---|---|---|---|---|
| EmoNeXt | même | FER2013 | 3 | +0.20 | [-0.37 ; +0.77] |
| ResMaskingNet | même | FER2013 | 1 | -0.10 | [-1.03 ; +0.85] |
| ResEmoteNet | même | FER2013 | 1 | -0.04 | [-1.13 ; +1.04] |
| ShuffViT-DFER | validation incluse | FER2013 | 1 | +1.37 | [+0.49 ; +2.24] |
| LOGO-Former | validation incluse | FER2013 | 1 | +0.07 | [-0.86 ; +1.00] |
| EmoNeXt | même | RAF-DB | 3 | -0.20 | [-0.93 ; +0.54] |
| ResMaskingNet | même | RAF-DB | 1 | -1.17 | [-2.35 ; +0.00] |
| ResEmoteNet | même | RAF-DB | 1 | -0.91 | [-2.41 ; +0.59] |
| ShuffViT-DFER | validation incluse | RAF-DB | 1 | +1.37 | [+0.07 ; +2.67] |
| LOGO-Former | validation incluse | RAF-DB | 1 | +2.80 | [+1.60 ; +4.04] |

- Trois modèles à règle égale, FER2013 : gain moyen +0.02 [-0.50 ; +0.54]
- Trois modèles à règle égale, RAF-DB : gain moyen -0.76 [-1.47 ; -0.05]
- Trois modèles à règle égale, moyenne des deux jeux : -0.37 [-0.81 ; +0.07]
- Deux modèles avec images de validation, FER2013 : gain moyen +0.72 [+0.07 ; +1.37]
- Deux modèles avec images de validation, RAF-DB : gain moyen +2.09 [+1.17 ; +3.01]
- Deux modèles avec images de validation, moyenne des deux jeux : +1.40 [+0.84 ; +1.97]
