# Solidité de deux conclusions (contrôle postérieur aux résultats)

## 1. RQ4 : tests de Wilcoxon du tableau V, avec et sans AffectNet (Holm sur sept modèles)

| Modèle | Gain, 9 différences | p | p (Holm) | Gain, FER2013 et RAF-DB | Positifs sur 6 | p | p (Holm) |
|---|---|---|---|---|---|---|---|
| EmoNeXt | +0.73 | 0.195 | 0.586 | +0.00 | 3 | 1.000 | 1.000 |
| ResMaskingNet | +0.36 | 0.312 | 0.586 | -0.18 | 2 | 0.625 | 1.000 |
| MSSTNet | +1.25 | 0.008 | 0.039 | +0.69 | 5 | 0.062 | 0.312 |
| ShuffViT-DFER | +1.82 | 0.004 | 0.027 | +1.60 | 6 | 0.031 | 0.219 |
| LOGO-Former | +1.78 | 0.004 | 0.027 | +1.39 | 6 | 0.031 | 0.219 |
| ResEmoteNet | +0.90 | 0.250 | 0.586 | +0.03 | 2 | 0.844 | 1.000 |
| FER-former | +3.27 | 0.020 | 0.078 | +1.15 | 5 | 0.156 | 0.625 |

Plus petite valeur corrigée atteignable avec six différences et sept tests : 0.219.

## 2. RQ2 : McNemar exact, EmoNeXt (un recadrage) contre ResMaskingNet (graine 2003), Holm sur 45 tests

| Graine d'EmoNeXt | Images | Paires significatives sur 45 | FER2013 : écart / p (Holm) | RAF-DB | AffectNet |
|---|---|---|---|---|---|
| 2001 | toutes | 39 | +2.54 / 1.5e-06 | +0.68 / 0.79 | +0.85 / 0.036 |
| 2001 | sans les copies exactes | 38 | +2.71 / 1.6e-06 | +0.68 / 1 | +0.73 / 0.19 |
| 2002 | toutes | 38 | +1.99 / 0.00038 | +0.16 / 1 | +0.51 / 0.62 |
| 2002 | sans les copies exactes | 38 | +2.18 / 0.00025 | +0.16 / 1 | +0.56 / 0.63 |
| 2003 | toutes | 38 | +1.67 / 0.0056 | +0.59 / 1 | -0.26 / 1 |
| 2003 | sans les copies exactes | 39 | +1.74 / 0.0079 | +0.59 / 1 | +1.15 / 0.004 |
