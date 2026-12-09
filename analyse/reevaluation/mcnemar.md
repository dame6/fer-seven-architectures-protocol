# Tests de McNemar exacts (analyses postérieures aux résultats)

## RQ2 : paires de modèles par jeu, graine 2003

| Jeu | A | B | n | A - B (pts) | seul A juste | seul B juste | p | p (Holm, 45) |
|---|---|---|---|---|---|---|---|---|
| FER2013 | EmoNeXt | ResMaskingNet | 7178 | +1.67 | 665 | 545 | 0.00062 | 0.0056 |
| FER2013 | EmoNeXt | MSSTNet | 7178 | +3.75 | 792 | 523 | 1.2e-13 | 2.8e-12 |
| FER2013 | EmoNeXt | ShuffViT-DFER | 7178 | +3.80 | 776 | 503 | 2.3e-14 | 5.7e-13 |
| FER2013 | EmoNeXt | LOGO-Former | 7178 | +4.60 | 843 | 513 | 2.7e-19 | 8.5e-18 |
| FER2013 | EmoNeXt | ResEmoteNet | 7178 | +10.99 | 1317 | 528 | 1.4e-77 | 6.1e-76 |
| FER2013 | ResMaskingNet | MSSTNet | 7178 | +2.08 | 722 | 573 | 3.8e-05 | 0.00046 |
| FER2013 | ResMaskingNet | ShuffViT-DFER | 7178 | +2.13 | 730 | 577 | 2.6e-05 | 0.00038 |
| FER2013 | ResMaskingNet | LOGO-Former | 7178 | +2.93 | 769 | 559 | 9.1e-09 | 1.7e-07 |
| FER2013 | ResMaskingNet | ResEmoteNet | 7178 | +9.32 | 1266 | 597 | 3.3e-55 | 1.4e-53 |
| FER2013 | MSSTNet | ShuffViT-DFER | 7178 | +0.06 | 696 | 692 | 0.94 | 1 |
| FER2013 | MSSTNet | LOGO-Former | 7178 | +0.85 | 649 | 588 | 0.088 | 0.62 |
| FER2013 | MSSTNet | ResEmoteNet | 7178 | +7.24 | 1152 | 632 | 3.5e-35 | 1.3e-33 |
| FER2013 | ShuffViT-DFER | LOGO-Former | 7178 | +0.79 | 669 | 612 | 0.12 | 0.71 |
| FER2013 | ShuffViT-DFER | ResEmoteNet | 7178 | +7.19 | 1180 | 664 | 1.5e-33 | 5.2e-32 |
| FER2013 | LOGO-Former | ResEmoteNet | 7178 | +6.39 | 1140 | 681 | 3.8e-27 | 1.2e-25 |
| RAF-DB | EmoNeXt | ResMaskingNet | 3068 | +0.59 | 162 | 144 | 0.33 | 1 |
| RAF-DB | EmoNeXt | MSSTNet | 3068 | +2.38 | 230 | 157 | 0.00024 | 0.0027 |
| RAF-DB | EmoNeXt | ShuffViT-DFER | 3068 | +5.51 | 293 | 124 | 7.2e-17 | 1.9e-15 |
| RAF-DB | EmoNeXt | LOGO-Former | 3068 | +4.95 | 279 | 127 | 3.4e-14 | 8.1e-13 |
| RAF-DB | EmoNeXt | ResEmoteNet | 3068 | +8.83 | 409 | 138 | 3.9e-32 | 1.3e-30 |
| RAF-DB | ResMaskingNet | MSSTNet | 3068 | +1.79 | 209 | 154 | 0.0045 | 0.036 |
| RAF-DB | ResMaskingNet | ShuffViT-DFER | 3068 | +4.92 | 295 | 144 | 4.8e-13 | 1e-11 |
| RAF-DB | ResMaskingNet | LOGO-Former | 3068 | +4.37 | 271 | 137 | 3.1e-11 | 6.1e-10 |
| RAF-DB | ResMaskingNet | ResEmoteNet | 3068 | +8.25 | 392 | 139 | 6.5e-29 | 2.2e-27 |
| RAF-DB | MSSTNet | ShuffViT-DFER | 3068 | +3.13 | 262 | 166 | 4e-06 | 6.4e-05 |
| RAF-DB | MSSTNet | LOGO-Former | 3068 | +2.57 | 216 | 137 | 3.1e-05 | 0.0004 |
| RAF-DB | MSSTNet | ResEmoteNet | 3068 | +6.45 | 367 | 169 | 7.4e-18 | 2.1e-16 |
| RAF-DB | ShuffViT-DFER | LOGO-Former | 3068 | -0.55 | 204 | 221 | 0.44 | 1 |
| RAF-DB | ShuffViT-DFER | ResEmoteNet | 3068 | +3.32 | 344 | 242 | 2.9e-05 | 0.0004 |
| RAF-DB | LOGO-Former | ResEmoteNet | 3068 | +3.88 | 339 | 220 | 5.5e-07 | 9.9e-06 |
| AffectNet | EmoNeXt | ResMaskingNet | 14518 | -0.26 | 992 | 1030 | 0.41 | 1 |
| AffectNet | EmoNeXt | MSSTNet | 14518 | +2.29 | 1217 | 884 | 3.9e-13 | 8.6e-12 |
| AffectNet | EmoNeXt | ShuffViT-DFER | 14518 | +3.83 | 1285 | 729 | 1.5e-35 | 5.7e-34 |
| AffectNet | EmoNeXt | LOGO-Former | 14518 | +2.68 | 1279 | 890 | 6.6e-17 | 1.9e-15 |
| AffectNet | EmoNeXt | ResEmoteNet | 14518 | +8.38 | 2133 | 916 | 1.8e-110 | 8.1e-109 |
| AffectNet | ResMaskingNet | MSSTNet | 14518 | +2.56 | 1325 | 954 | 8e-15 | 2.1e-13 |
| AffectNet | ResMaskingNet | ShuffViT-DFER | 14518 | +4.09 | 1457 | 863 | 3.4e-35 | 1.3e-33 |
| AffectNet | ResMaskingNet | LOGO-Former | 14518 | +2.94 | 1373 | 946 | 7.2e-19 | 2.2e-17 |
| AffectNet | ResMaskingNet | ResEmoteNet | 14518 | +8.64 | 2170 | 915 | 3.9e-116 | 1.8e-114 |
| AffectNet | MSSTNet | ShuffViT-DFER | 14518 | +1.54 | 1157 | 934 | 1.2e-06 | 2e-05 |
| AffectNet | MSSTNet | LOGO-Former | 14518 | +0.39 | 941 | 885 | 0.2 | 0.99 |
| AffectNet | MSSTNet | ResEmoteNet | 14518 | +6.09 | 1907 | 1023 | 9.9e-61 | 4.2e-59 |
| AffectNet | ShuffViT-DFER | LOGO-Former | 14518 | -1.15 | 985 | 1152 | 0.00033 | 0.0033 |
| AffectNet | ShuffViT-DFER | ResEmoteNet | 14518 | +4.55 | 1810 | 1149 | 3.8e-34 | 1.4e-32 |
| AffectNet | LOGO-Former | ResEmoteNet | 14518 | +5.70 | 1847 | 1019 | 1.4e-54 | 5.6e-53 |

Paires significatives après Holm : 38/45.
Non significatives : FER2013 MSSTNet/ShuffViT-DFER (+0.06, p Holm 1); FER2013 MSSTNet/LOGO-Former (+0.85, p Holm 0.62); FER2013 ShuffViT-DFER/LOGO-Former (+0.79, p Holm 0.71); RAF-DB EmoNeXt/ResMaskingNet (+0.59, p Holm 1); RAF-DB ShuffViT-DFER/LOGO-Former (-0.55, p Holm 1); AffectNet EmoNeXt/ResMaskingNet (-0.26, p Holm 1); AffectNet MSSTNet/LOGO-Former (+0.39, p Holm 0.99)

## RQ2 : paires de modèles par jeu, graine 2003, sans les copies exactes

| Jeu | A | B | n | A - B (pts) | seul A juste | seul B juste | p | p (Holm, 45) |
|---|---|---|---|---|---|---|---|---|
| FER2013 | EmoNeXt | ResMaskingNet | 6610 | +1.74 | 645 | 530 | 0.00087 | 0.0079 |
| FER2013 | EmoNeXt | MSSTNet | 6610 | +3.75 | 767 | 519 | 4.9e-12 | 1.1e-10 |
| FER2013 | EmoNeXt | ShuffViT-DFER | 6610 | +3.40 | 720 | 495 | 1.2e-10 | 2.4e-09 |
| FER2013 | EmoNeXt | LOGO-Former | 6610 | +4.31 | 794 | 509 | 2.8e-15 | 7.6e-14 |
| FER2013 | EmoNeXt | ResEmoteNet | 6610 | +11.88 | 1303 | 518 | 7.8e-78 | 3.3e-76 |
| FER2013 | ResMaskingNet | MSSTNet | 6610 | +2.01 | 688 | 555 | 0.00018 | 0.0023 |
| FER2013 | ResMaskingNet | ShuffViT-DFER | 6610 | +1.66 | 676 | 566 | 0.002 | 0.016 |
| FER2013 | ResMaskingNet | LOGO-Former | 6610 | +2.57 | 717 | 547 | 1.9e-06 | 3.5e-05 |
| FER2013 | ResMaskingNet | ResEmoteNet | 6610 | +10.14 | 1245 | 575 | 1.1e-56 | 4.5e-55 |
| FER2013 | MSSTNet | ShuffViT-DFER | 6610 | -0.35 | 652 | 675 | 0.55 | 1 |
| FER2013 | MSSTNet | LOGO-Former | 6610 | +0.56 | 611 | 574 | 0.3 | 1 |
| FER2013 | MSSTNet | ResEmoteNet | 6610 | +8.12 | 1140 | 603 | 2.6e-38 | 9.6e-37 |
| FER2013 | ShuffViT-DFER | LOGO-Former | 6610 | +0.91 | 638 | 578 | 0.091 | 0.54 |
| FER2013 | ShuffViT-DFER | ResEmoteNet | 6610 | +8.47 | 1165 | 605 | 6e-41 | 2.3e-39 |
| FER2013 | LOGO-Former | ResEmoteNet | 6610 | +7.56 | 1125 | 625 | 3.1e-33 | 1.1e-31 |
| RAF-DB | EmoNeXt | ResMaskingNet | 3068 | +0.59 | 162 | 144 | 0.33 | 1 |
| RAF-DB | EmoNeXt | MSSTNet | 3068 | +2.38 | 230 | 157 | 0.00024 | 0.0029 |
| RAF-DB | EmoNeXt | ShuffViT-DFER | 3068 | +5.51 | 293 | 124 | 7.2e-17 | 2e-15 |
| RAF-DB | EmoNeXt | LOGO-Former | 3068 | +4.95 | 279 | 127 | 3.4e-14 | 8.8e-13 |
| RAF-DB | EmoNeXt | ResEmoteNet | 3068 | +8.83 | 409 | 138 | 3.9e-32 | 1.4e-30 |
| RAF-DB | ResMaskingNet | MSSTNet | 3068 | +1.79 | 209 | 154 | 0.0045 | 0.032 |
| RAF-DB | ResMaskingNet | ShuffViT-DFER | 3068 | +4.92 | 295 | 144 | 4.8e-13 | 1.2e-11 |
| RAF-DB | ResMaskingNet | LOGO-Former | 3068 | +4.37 | 271 | 137 | 3.1e-11 | 6.7e-10 |
| RAF-DB | ResMaskingNet | ResEmoteNet | 3068 | +8.25 | 392 | 139 | 6.5e-29 | 2.2e-27 |
| RAF-DB | MSSTNet | ShuffViT-DFER | 3068 | +3.13 | 262 | 166 | 4e-06 | 6.8e-05 |
| RAF-DB | MSSTNet | LOGO-Former | 3068 | +2.57 | 216 | 137 | 3.1e-05 | 0.00043 |
| RAF-DB | MSSTNet | ResEmoteNet | 3068 | +6.45 | 367 | 169 | 7.4e-18 | 2.1e-16 |
| RAF-DB | ShuffViT-DFER | LOGO-Former | 3068 | -0.55 | 204 | 221 | 0.44 | 1 |
| RAF-DB | ShuffViT-DFER | ResEmoteNet | 3068 | +3.32 | 344 | 242 | 2.9e-05 | 0.00043 |
| RAF-DB | LOGO-Former | ResEmoteNet | 3068 | +3.88 | 339 | 220 | 5.5e-07 | 1e-05 |
| AffectNet | EmoNeXt | ResMaskingNet | 12830 | +1.15 | 936 | 788 | 0.0004 | 0.004 |
| AffectNet | EmoNeXt | MSSTNet | 12830 | +3.44 | 1137 | 696 | 5.3e-25 | 1.6e-23 |
| AffectNet | EmoNeXt | ShuffViT-DFER | 12830 | +4.94 | 1199 | 565 | 1.9e-52 | 7.8e-51 |
| AffectNet | EmoNeXt | LOGO-Former | 12830 | +3.69 | 1194 | 721 | 2.2e-27 | 7e-26 |
| AffectNet | EmoNeXt | ResEmoteNet | 12830 | +9.42 | 1928 | 720 | 3.5e-126 | 1.6e-124 |
| AffectNet | ResMaskingNet | MSSTNet | 12830 | +2.28 | 1176 | 883 | 1.2e-10 | 2.4e-09 |
| AffectNet | ResMaskingNet | ShuffViT-DFER | 12830 | +3.79 | 1278 | 792 | 9.2e-27 | 2.9e-25 |
| AffectNet | ResMaskingNet | LOGO-Former | 12830 | +2.53 | 1205 | 880 | 1.2e-12 | 2.8e-11 |
| AffectNet | ResMaskingNet | ResEmoteNet | 12830 | +8.26 | 1911 | 851 | 1.3e-92 | 5.9e-91 |
| AffectNet | MSSTNet | ShuffViT-DFER | 12830 | +1.50 | 1030 | 837 | 8.7e-06 | 0.00014 |
| AffectNet | MSSTNet | LOGO-Former | 12830 | +0.25 | 821 | 789 | 0.44 | 1 |
| AffectNet | MSSTNet | ResEmoteNet | 12830 | +5.98 | 1680 | 913 | 7e-52 | 2.8e-50 |
| AffectNet | ShuffViT-DFER | LOGO-Former | 12830 | -1.25 | 871 | 1032 | 0.00024 | 0.0029 |
| AffectNet | ShuffViT-DFER | ResEmoteNet | 12830 | +4.47 | 1591 | 1017 | 1.9e-29 | 6.6e-28 |
| AffectNet | LOGO-Former | ResEmoteNet | 12830 | +5.73 | 1631 | 896 | 5.8e-49 | 2.3e-47 |

Paires significatives après Holm : 39/45.
Non significatives : FER2013 MSSTNet/ShuffViT-DFER (-0.35, p Holm 1); FER2013 MSSTNet/LOGO-Former (+0.56, p Holm 1); FER2013 ShuffViT-DFER/LOGO-Former (+0.91, p Holm 0.54); RAF-DB EmoNeXt/ResMaskingNet (+0.59, p Holm 1); RAF-DB ShuffViT-DFER/LOGO-Former (-0.55, p Holm 1); AffectNet MSSTNet/LOGO-Former (+0.25, p Holm 1)

## RQ4 : combiné contre par jeu, FER2013 et RAF-DB (7 classes)

| Modèle | Graine | Jeu | Gain du combiné (pts) | p | p (Holm) |
|---|---|---|---|---|---|
| EmoNeXt | 2001 | FER2013 | +0.42 | 0.35 | 1 |
| EmoNeXt | 2001 | RAF-DB | -0.65 | 0.24 | 1 |
| EmoNeXt | 2002 | FER2013 | -0.22 | 0.63 | 1 |
| EmoNeXt | 2002 | RAF-DB | +0.62 | 0.29 | 1 |
| EmoNeXt | 2003 | FER2013 | +0.40 | 0.38 | 1 |
| EmoNeXt | 2003 | RAF-DB | -0.55 | 0.37 | 1 |
| ResMaskingNet | 2003 | FER2013 | -0.10 | 0.86 | 1 |
| ResMaskingNet | 2003 | RAF-DB | -1.17 | 0.058 | 0.63 |
| ResEmoteNet | 2003 | FER2013 | -0.04 | 0.96 | 1 |
| ResEmoteNet | 2003 | RAF-DB | -0.91 | 0.25 | 1 |
| ShuffViT-DFER | 2003 | FER2013 | +1.37 | 0.0025 | 0.032 |
| ShuffViT-DFER | 2003 | RAF-DB | +1.37 | 0.045 | 0.54 |
| LOGO-Former | 2003 | FER2013 | +0.07 | 0.91 | 1 |
| LOGO-Former | 2003 | RAF-DB | +2.80 | 9.1e-06 | 0.00013 |
