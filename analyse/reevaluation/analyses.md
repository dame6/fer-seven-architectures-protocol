# Analyses de la réévaluation par inférence

## 1. FER2013 : PublicTest et PrivateTest séparés (modèle par jeu)

EmoNeXt : dix recadrages, trois graines. Autres modèles : graine 2003.

| Modèle | Test complet (7 178) | PublicTest (3 589) | PrivateTest (3 589) |
|---|---|---|---|
| EmoNeXt | 72.43 ± 0.49 | 72.26 ± 0.64 | 72.59 ± 0.42 |
| ResMaskingNet | 70.12 | 69.04 | 71.19 |
| MSSTNet | 68.04 | 67.40 | 68.68 |
| ShuffViT-DFER | 67.99 | 67.07 | 68.90 |
| LOGO-Former | 67.19 | 67.07 | 67.32 |
| ResEmoteNet | 60.80 | 60.30 | 61.30 |

Écart au chiffre publié sur PrivateTest :
- EmoNeXt : publié 73.34, obtenu 72.59, écart -0.75 ; IC 95 % de l'écart [-1.79 ; +0.29]
- ResMaskingNet : publié 74.14, obtenu 71.19, écart -2.95
- ResEmoteNet : publié 79.79, obtenu 61.30, écart -18.49

## 2. Effet mesuré des doublons avec le jeu d'entraînement du même jeu (modèle par jeu)

EmoNeXt : moyenne des trois graines (FER2013 : dix recadrages ; autres jeux : un recadrage). Autres : graine 2003.

| Modèle | Jeu | Doublons | n doublons | Accuracy complète | sur les doublons | sans les doublons | Écart | F1 macro complet | F1 macro sans doublons |
|---|---|---|---|---|---|---|---|---|---|
| EmoNeXt | FER2013 | exacts | 568 | 72.43 | 93.84 | 70.58 | +1.84 | 71.19 | 68.04 |
| ResMaskingNet | FER2013 | exacts | 568 | 70.12 | 93.49 | 68.11 | +2.01 | 68.50 | 65.00 |
| MSSTNet | FER2013 | exacts | 568 | 68.04 | 90.67 | 66.10 | +1.94 | 66.21 | 62.50 |
| ShuffViT-DFER | FER2013 | exacts | 568 | 67.99 | 85.92 | 66.44 | +1.54 | 64.19 | 60.72 |
| LOGO-Former | FER2013 | exacts | 568 | 67.19 | 86.44 | 65.54 | +1.65 | 62.12 | 58.82 |
| ResEmoteNet | FER2013 | exacts | 568 | 60.80 | 93.66 | 57.97 | +2.82 | 59.19 | 54.61 |
| EmoNeXt | FER2013 | quasi-doublons | 738 | 72.43 | 91.46 | 70.24 | +2.18 | 71.19 | 67.29 |
| ResMaskingNet | FER2013 | quasi-doublons | 738 | 70.12 | 90.65 | 67.76 | +2.35 | 68.50 | 64.14 |
| MSSTNet | FER2013 | quasi-doublons | 738 | 68.04 | 88.21 | 65.73 | +2.31 | 66.21 | 61.44 |
| ShuffViT-DFER | FER2013 | quasi-doublons | 738 | 67.99 | 81.84 | 66.40 | +1.59 | 64.19 | 60.21 |
| LOGO-Former | FER2013 | quasi-doublons | 738 | 67.19 | 84.01 | 65.26 | +1.93 | 62.12 | 58.12 |
| ResEmoteNet | FER2013 | quasi-doublons | 738 | 60.80 | 90.51 | 57.39 | +3.41 | 59.19 | 53.38 |
| EmoNeXt | AffectNet | exacts | 1688 | 71.73 | 88.96 | 69.46 | +2.27 | 68.23 | 67.98 |
| ResMaskingNet | AffectNet | exacts | 1688 | 71.36 | 92.00 | 68.64 | +2.72 | 67.69 | 66.76 |
| MSSTNet | AffectNet | exacts | 1688 | 68.80 | 87.38 | 66.36 | +2.44 | 64.85 | 64.94 |
| ShuffViT-DFER | AffectNet | exacts | 1688 | 67.27 | 85.60 | 64.86 | +2.41 | 62.91 | 63.27 |
| LOGO-Former | AffectNet | exacts | 1688 | 68.42 | 85.96 | 66.11 | +2.31 | 64.34 | 64.40 |
| ResEmoteNet | AffectNet | exacts | 1688 | 62.72 | 80.45 | 60.38 | +2.33 | 57.83 | 57.99 |
| EmoNeXt | AffectNet | quasi-doublons | 1991 | 71.73 | 86.51 | 69.38 | +2.35 | 68.23 | 67.40 |
| ResMaskingNet | AffectNet | quasi-doublons | 1991 | 71.36 | 89.45 | 68.48 | +2.88 | 67.69 | 66.05 |
| MSSTNet | AffectNet | quasi-doublons | 1991 | 68.80 | 84.83 | 66.26 | +2.55 | 64.85 | 64.27 |
| ShuffViT-DFER | AffectNet | quasi-doublons | 1991 | 67.27 | 82.92 | 64.78 | +2.49 | 62.91 | 62.58 |
| LOGO-Former | AffectNet | quasi-doublons | 1991 | 68.42 | 83.68 | 65.99 | +2.43 | 64.34 | 63.72 |
| ResEmoteNet | AffectNet | quasi-doublons | 1991 | 62.72 | 78.55 | 60.20 | +2.52 | 57.83 | 57.14 |
| EmoNeXt | RAF-DB | quasi-doublons | 38 | 87.44 | 95.61 | 87.34 | +0.10 | 80.67 | 80.43 |
| ResMaskingNet | RAF-DB | quasi-doublons | 38 | 86.96 | 100.00 | 86.80 | +0.16 | 79.93 | 79.63 |
| MSSTNet | RAF-DB | quasi-doublons | 38 | 85.17 | 89.47 | 85.12 | +0.05 | 77.00 | 76.78 |
| ShuffViT-DFER | RAF-DB | quasi-doublons | 38 | 82.04 | 86.84 | 81.98 | +0.06 | 72.96 | 72.77 |
| LOGO-Former | RAF-DB | quasi-doublons | 38 | 82.59 | 84.21 | 82.57 | +0.02 | 74.11 | 73.97 |
| ResEmoteNet | RAF-DB | quasi-doublons | 38 | 78.72 | 94.74 | 78.51 | +0.20 | 69.36 | 68.98 |

- FER2013, exact : écart de 1.54 à 2.82 point(s)
- FER2013, proche : écart de 1.59 à 3.41 point(s)
- AffectNet, exact : écart de 2.27 à 2.72 point(s)
- AffectNet, proche : écart de 2.35 à 2.88 point(s)
- RAF-DB, proche : écart de 0.02 à 0.20 point(s)

Classement sans les doublons (accuracy), graine 2003 pour tous :
- FER2013 (exact) sans doublons : EmoNeXt 70.26 > ResMaskingNet 68.11 > ShuffViT-DFER 66.44 > MSSTNet 66.10 > LOGO-Former 65.54 > ResEmoteNet 57.97
- FER2013 complet, même graine : EmoNeXt 72.12 > ResMaskingNet 70.12 > MSSTNet 68.04 > ShuffViT-DFER 67.99 > LOGO-Former 67.19 > ResEmoteNet 60.80
- FER2013 (proche) sans doublons : EmoNeXt 69.95 > ResMaskingNet 67.76 > ShuffViT-DFER 66.40 > MSSTNet 65.73 > LOGO-Former 65.26 > ResEmoteNet 57.39
- FER2013 complet, même graine : EmoNeXt 72.12 > ResMaskingNet 70.12 > MSSTNet 68.04 > ShuffViT-DFER 67.99 > LOGO-Former 67.19 > ResEmoteNet 60.80
- AffectNet (exact) sans doublons : EmoNeXt 69.80 > ResMaskingNet 68.64 > MSSTNet 66.36 > LOGO-Former 66.11 > ShuffViT-DFER 64.86 > ResEmoteNet 60.38
- AffectNet complet, même graine : ResMaskingNet 71.36 > EmoNeXt 71.10 > MSSTNet 68.80 > LOGO-Former 68.42 > ShuffViT-DFER 67.27 > ResEmoteNet 62.72
- AffectNet (proche) sans doublons : EmoNeXt 69.75 > ResMaskingNet 68.48 > MSSTNet 66.26 > LOGO-Former 65.99 > ShuffViT-DFER 64.78 > ResEmoteNet 60.20
- AffectNet complet, même graine : ResMaskingNet 71.36 > EmoNeXt 71.10 > MSSTNet 68.80 > LOGO-Former 68.42 > ShuffViT-DFER 67.27 > ResEmoteNet 62.72

## 3. EmoNeXt par jeu avec un seul recadrage central (même procédure que les autres modèles)

| Jeu | Dix recadrages (enregistré) acc / F1 | Un recadrage (PC) acc / F1 | ResMaskingNet acc / F1 |
|---|---|---|---|
| FER2013 | 72.45 / 71.21 | 72.18 ± 0.44 / 70.87 ± 0.76 | 70.06 / 68.67 |
| RAF-DB | 87.57 / 81.06 | 87.44 ± 0.28 / 80.67 ± 0.72 | 86.56 / 79.55 |
| AffectNet | 72.01 / 68.55 | 71.73 ± 0.57 / 68.23 ± 0.48 | 71.41 / 67.80 |

Dix recadrages (référence) pour EmoNeXt : Friedman 3 blocs χ² = 17.14, p = 0.0088, W = 0.952 ; 9 blocs χ² = 51.67, p = 2.2e-09, W = 0.957 ; paires gagnées dans les 9 blocs : 17/21 ; EmoNeXt > ResMaskingNet dans 8/9 blocs
Rang moyen par jeu (moyennes des graines) : EmoNeXt 1.00, ResMaskingNet 2.00, MSSTNet 3.33, ShuffViT-DFER 4.33, LOGO-Former 4.33, ResEmoteNet 6.00, FER-former 7.00
EmoNeXt moins ResMaskingNet par jeu : FER2013 +2.40, RAF-DB +1.01, AffectNet +0.60

Un recadrage pour EmoNeXt : Friedman 3 blocs χ² = 17.14, p = 0.0088, W = 0.952 ; 9 blocs χ² = 51.67, p = 2.2e-09, W = 0.957 ; paires gagnées dans les 9 blocs : 17/21 ; EmoNeXt > ResMaskingNet dans 8/9 blocs
Rang moyen par jeu (moyennes des graines) : EmoNeXt 1.00, ResMaskingNet 2.00, MSSTNet 3.33, ShuffViT-DFER 4.33, LOGO-Former 4.33, ResEmoteNet 6.00, FER-former 7.00
EmoNeXt moins ResMaskingNet par jeu : FER2013 +2.13, RAF-DB +0.88, AffectNet +0.31

## 4a. RQ4, valeurs d'origine (contrôle)

| Modèle | Δ FER2013 | Δ RAF-DB | Δ AffectNet | Δ moyen | différences positives | p | p (Holm) |
|---|---|---|---|---|---|---|---|
| EmoNeXt | -0.13 | -0.15 | +1.80 | +0.51 | 5/9 | 0.4961 | 0.7500 |
| ResMaskingNet | +0.19 | -0.54 | +1.43 | +0.36 | 5/9 | 0.3125 | 0.7500 |
| MSSTNet | +0.90 | +0.49 | +2.35 | +1.25 | 8/9 | 0.0078 | 0.0391 |
| ShuffViT-DFER | +1.22 | +1.99 | +2.27 | +1.82 | 9/9 | 0.0039 | 0.0273 |
| LOGO-Former | +0.79 | +1.98 | +2.56 | +1.78 | 9/9 | 0.0039 | 0.0273 |
| ResEmoteNet | +0.50 | -0.45 | +2.63 | +0.90 | 5/9 | 0.2500 | 0.7500 |
| FER-former | +0.84 | +1.47 | +7.52 | +3.27 | 8/9 | 0.0195 | 0.0781 |
- Tous, FER2013 + RAF-DB : Δ moyen +0.65, 28/42 positives, Wilcoxon p = 7.9e-04
- Tous, trois jeux : Δ moyen +1.41, 49/63 positives, Wilcoxon p = 1.7e-08
- Même règle de sélection (4 modèles), FER2013 + RAF-DB : Δ moyen +0.22, 11/24 positives, Wilcoxon p = 7.0e-01
- Même règle de sélection (4 modèles), trois jeux : Δ moyen +1.26, 23/36 positives, Wilcoxon p = 1.9e-03
- Combiné avec les images de validation (3 modèles), FER2013 + RAF-DB : Δ moyen +1.23, 17/18 positives, Wilcoxon p = 2.3e-05
- Combiné avec les images de validation (3 modèles), trois jeux : Δ moyen +1.62, 26/27 positives, Wilcoxon p = 4.5e-08
- Sans EmoNeXt, FER2013 + RAF-DB : Δ moyen +0.78, 26/36 positives, Wilcoxon p = 3.2e-04
- Sans EmoNeXt, trois jeux : Δ moyen +1.56, 44/54 positives, Wilcoxon p = 4.0e-08

## 4b. RQ4 avec EmoNeXt comparable : un recadrage et époque choisie sur validation des deux côtés

| Modèle | Δ FER2013 | Δ RAF-DB | Δ AffectNet | Δ moyen | différences positives | p | p (Holm) |
|---|---|---|---|---|---|---|---|
| EmoNeXt | +0.20 | -0.20 | +2.18 | +0.73 | 6/9 | 0.1953 | 0.5859 |
| ResMaskingNet | +0.19 | -0.54 | +1.43 | +0.36 | 5/9 | 0.3125 | 0.5859 |
| MSSTNet | +0.90 | +0.49 | +2.35 | +1.25 | 8/9 | 0.0078 | 0.0391 |
| ShuffViT-DFER | +1.22 | +1.99 | +2.27 | +1.82 | 9/9 | 0.0039 | 0.0273 |
| LOGO-Former | +0.79 | +1.98 | +2.56 | +1.78 | 9/9 | 0.0039 | 0.0273 |
| ResEmoteNet | +0.50 | -0.45 | +2.63 | +0.90 | 5/9 | 0.2500 | 0.5859 |
| FER-former | +0.84 | +1.47 | +7.52 | +3.27 | 8/9 | 0.0195 | 0.0781 |
- Tous, FER2013 + RAF-DB : Δ moyen +0.67, 29/42 positives, Wilcoxon p = 4.8e-04
- Tous, trois jeux : Δ moyen +1.44, 50/63 positives, Wilcoxon p = 1.1e-08
- Même règle de sélection (4 modèles), FER2013 + RAF-DB : Δ moyen +0.25, 12/24 positives, Wilcoxon p = 5.6e-01
- Même règle de sélection (4 modèles), trois jeux : Δ moyen +1.31, 24/36 positives, Wilcoxon p = 1.3e-03
- Combiné avec les images de validation (3 modèles), FER2013 + RAF-DB : Δ moyen +1.23, 17/18 positives, Wilcoxon p = 2.3e-05
- Combiné avec les images de validation (3 modèles), trois jeux : Δ moyen +1.62, 26/27 positives, Wilcoxon p = 4.5e-08
- Sans EmoNeXt, FER2013 + RAF-DB : Δ moyen +0.78, 26/36 positives, Wilcoxon p = 3.2e-04
- Sans EmoNeXt, trois jeux : Δ moyen +1.56, 44/54 positives, Wilcoxon p = 4.0e-08

EmoNeXt, différences par graine (2001, 2002, 2003) :
- FER2013 : +0.42, -0.22, +0.40 ; par jeu 72.65, 72.11, 71.79 ; combiné 73.07, 71.89, 72.19
- RAF-DB : -0.65, +0.62, -0.55 ; par jeu 87.65, 87.13, 87.55 ; combiné 86.99, 87.74, 86.99
- AffectNet : +1.79, +1.79, +2.96 ; par jeu 72.52, 72.32, 71.32 ; combiné 74.31, 74.11, 74.28

## 4c. RQ4 sur les images de test sans doublon exact avec le jeu combiné

EmoNeXt : trois graines, un recadrage. Autres : graine 2003 (pas de poids combinés pour MSSTNet ni FER-former).

| Modèle | Jeu | Gain sur le test comparé | Gain sans doublons |
|---|---|---|---|
| EmoNeXt | FER2013 | +0.20 | +0.17 |
| EmoNeXt | AffectNet | +2.18 | +1.44 |
| ResMaskingNet | FER2013 | -0.10 | +0.00 |
| ResMaskingNet | AffectNet | +1.64 | +1.80 |
| ShuffViT-DFER | FER2013 | +1.37 | +1.30 |
| ShuffViT-DFER | AffectNet | +2.30 | +2.14 |
| LOGO-Former | FER2013 | +0.07 | +0.08 |
| LOGO-Former | AffectNet | +2.69 | +3.05 |
| ResEmoteNet | FER2013 | -0.04 | +0.17 |
| ResEmoteNet | AffectNet | +2.67 | +1.30 |

## 5. RQ4 sur AffectNet : modèle par jeu limité aux 7 classes communes au moment du test

Meilleur score hors « mépris » du modèle à 8 classes, sur les 13 206 images. EmoNeXt : trois graines. Autres : graine 2003.

« Sans doublons » : gain (limité à 7) sur les images sans copie exacte dans le jeu combiné ; pas de prédictions combinées pour MSSTNet.

| Modèle | Prédictions « mépris » (%) | Par jeu, 8 sorties | Par jeu, limité à 7 | Combiné | Gain (8 sorties) | Gain (limité à 7) | Sans doublons |
|---|---|---|---|---|---|---|---|
| EmoNeXt | 2.77 | 72.06 | 73.37 | 74.23 | +2.18 | +0.86 | +0.20 |
| ResMaskingNet | 2.64 | 71.88 | 73.10 | 73.51 | +1.64 | +0.41 | +0.56 |
| MSSTNet | 2.08 | 69.59 | 70.65 | 72.34 | +2.75 | +1.69 | sans objet |
| ShuffViT-DFER | 2.63 | 67.83 | 68.97 | 70.13 | +2.30 | +1.16 | +1.11 |
| LOGO-Former | 2.08 | 69.23 | 70.04 | 71.92 | +2.69 | +1.89 | +2.22 |
| ResEmoteNet | 2.79 | 63.97 | 65.21 | 66.64 | +2.67 | +1.43 | +0.20 |
