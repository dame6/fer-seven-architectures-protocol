### Comparaisons appariées entre architectures (blocs : jeu × graine, entraînement par jeu)

| Modèle A | Modèle B | Écart moyen A−B (pts) | Blocs où A > B (/9) | p Wilcoxon | p Wilcoxon (Holm) | p t apparié | p t apparié (Holm) |
|---|---|---|---|---|---|---|---|
| ResMaskingNet | ResEmoteNet | +8.71 | 9 | 0.0039 | 0.0820 | 7.8e-09 | 1.6e-07 |
| MSSTNet | ResEmoteNet | +6.45 | 9 | 0.0039 | 0.0820 | 4.2e-08 | 8.5e-07 |
| EmoNeXt | ShuffViT-DFER | +4.78 | 9 | 0.0039 | 0.0820 | 6.8e-08 | 1.3e-06 |
| ResMaskingNet | MSSTNet | +2.25 | 9 | 0.0039 | 0.0820 | 9.2e-08 | 1.7e-06 |
| EmoNeXt | ResEmoteNet | +10.04 | 9 | 0.0039 | 0.0820 | 1.2e-07 | 2.1e-06 |
| ResMaskingNet | LOGO-Former | +3.23 | 9 | 0.0039 | 0.0820 | 3.5e-07 | 5.6e-06 |
| LOGO-Former | ResEmoteNet | +5.47 | 9 | 0.0039 | 0.0820 | 5.7e-07 | 8.6e-06 |
| EmoNeXt | FER-former | +11.79 | 9 | 0.0039 | 0.0820 | 1.1e-06 | 1.5e-05 |
| EmoNeXt | LOGO-Former | +4.57 | 9 | 0.0039 | 0.0820 | 1.1e-06 | 1.5e-05 |
| ResMaskingNet | FER-former | +10.46 | 9 | 0.0039 | 0.0820 | 2.6e-06 | 3.1e-05 |
| EmoNeXt | MSSTNet | +3.59 | 9 | 0.0039 | 0.0820 | 4e-06 | 4.4e-05 |
| ResMaskingNet | ShuffViT-DFER | +3.44 | 9 | 0.0039 | 0.0820 | 1e-05 | 0.0001 |
| MSSTNet | FER-former | +8.20 | 9 | 0.0039 | 0.0820 | 1e-05 | 0.0001 |
| ShuffViT-DFER | ResEmoteNet | +5.26 | 9 | 0.0039 | 0.0820 | 4.4e-05 | 0.00035 |
| LOGO-Former | FER-former | +7.22 | 9 | 0.0039 | 0.0820 | 4.5e-05 | 0.00035 |
| ShuffViT-DFER | FER-former | +7.01 | 9 | 0.0039 | 0.0820 | 0.00018 | 0.0011 |
| MSSTNet | LOGO-Former | +0.98 | 9 | 0.0039 | 0.0820 | 0.0024 | 0.012 |
| EmoNeXt | ResMaskingNet | +1.34 | 8 | 0.0078 | 0.0820 | 0.0026 | 0.012 |
| MSSTNet | ShuffViT-DFER | +1.19 | 8 | 0.0195 | 0.0820 | 0.018 | 0.053 |
| ResEmoteNet | FER-former | +1.75 | 8 | 0.0273 | 0.0820 | 0.049 | 0.098 |
| ShuffViT-DFER | LOGO-Former | -0.21 | 4 | 0.5703 | 0.5703 | 0.54 | 0.54 |

Avec 9 blocs, la plus petite valeur p exacte du Wilcoxon bilatéral est 2/2^9 ; après correction de Holm sur 21 comparaisons, aucune paire ne peut atteindre 0,05. Le t apparié (sensibilité) est donc rapporté aussi.
