### RQ4 — Gain d'accuracy de l'entraînement combiné par rapport à l'entraînement par jeu (points)

| Modèle | Δ FER2013 | Δ RAF-DB | Δ AffectNet (7 cl.) | Δ moyen | p (Wilcoxon) | n |
|---|---|---|---|---|---|---|
| EmoNeXt | -0.13 | -0.15 | +1.80 | +0.51 | 0.4961 | 9 |
| ResMaskingNet | +0.19 | -0.54 | +1.43 | +0.36 | 0.3125 | 9 |
| MSSTNet | +0.90 | +0.49 | +2.35 | +1.25 | 0.0078 | 9 |
| ShuffViT-DFER | +1.22 | +1.99 | +2.27 | +1.82 | 0.0039 | 9 |
| LOGO-Former | +0.79 | +1.98 | +2.56 | +1.78 | 0.0039 | 9 |
| ResEmoteNet | +0.50 | -0.45 | +2.63 | +0.90 | 0.2500 | 9 |
| FER-former | +0.84 | +1.47 | +7.52 | +3.27 | 0.0195 | 9 |

AffectNet : accuracy de l'entraînement par jeu recalculée sur les 7 classes de base à partir des matrices de confusion (images « mépris » écartées ; une prédiction « mépris » reste une erreur).
