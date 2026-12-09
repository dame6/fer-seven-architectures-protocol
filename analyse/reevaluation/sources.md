# Source des images dans la variante d'AffectNet (analyse postérieure aux résultats)

## 1. Images FFHQ par dossier

| Découpage | Classe | Images | FFHQ |
|---|---|---|---|
| Train | angry | 1500 | 0 |
| Train | contempt | 1559 | 0 |
| Train | disgust | 1229 | 0 |
| Train | fear | 1512 | 0 |
| Train | happy | 2340 | 2295 |
| Train | neutral | 2758 | 2630 |
| Train | sad | 3091 | 0 |
| Train | surprise | 2119 | 0 |
| Test | angry | 1718 | 0 |
| Test | Contempt | 1312 | 92 |
| Test | disgust | 1248 | 47 |
| Test | fear | 1664 | 0 |
| Test | happy | 2704 | 2704 |
| Test | neutral | 2368 | 2368 |
| Test | sad | 1584 | 0 |
| Test | surprise | 1920 | 574 |

## 2. Images de test FFHQ hors « joie » et « neutre » (713), modèles aux poids conservés

| Modèle | Graine | Surprise FFHQ reconnue | Surprise autre reconnue | FFHQ répondues neutre ou joie : surprise / mépris / dégoût | Surprise→neutre : tout / sans FFHQ | Accuracy : tout / sans les 713 | Écart |
|---|---|---|---|---|---|---|---|
| EmoNeXt | 2001 | 3.8 % | 67.6 % | 95.1 / 97.8 / 95.7 % | 26.1 / 0.8 % | 72.21 / 75.76 | +3.55 |
| EmoNeXt | 2002 | 5.6 % | 67.0 % | 93.6 / 97.8 / 100.0 % | 25.3 / 0.4 % | 71.87 / 75.34 | +3.47 |
| EmoNeXt | 2003 | 2.8 % | 70.5 % | 96.7 / 98.9 / 97.9 % | 26.4 / 0.5 % | 71.10 / 74.65 | +3.55 |
| ResMaskingNet | 2003 | 0.7 % | 69.3 % | 98.6 / 100.0 / 97.9 % | 25.8 / 0.4 % | 71.36 / 75.01 | +3.65 |
| MSSTNet | 2003 | 0.3 % | 61.1 % | 99.5 / 100.0 / 100.0 % | 26.7 / 0.3 % | 68.80 / 72.34 | +3.54 |
| ShuffViT-DFER | 2003 | 0.0 % | 66.8 % | 100.0 / 98.9 / 100.0 % | 27.8 / 0.0 % | 67.27 / 70.74 | +3.47 |
| LOGO-Former | 2003 | 0.3 % | 60.8 % | 99.0 / 98.9 / 100.0 % | 25.7 / 0.0 % | 68.42 / 71.94 | +3.52 |
| ResEmoteNet | 2003 | 2.4 % | 52.7 % | 96.7 / 100.0 / 100.0 % | 26.5 / 0.2 % | 62.72 / 65.85 | +3.14 |

Ordre à la graine 2003, test complet : ResMaskingNet, EmoNeXt, MSSTNet, LOGO-Former, ShuffViT-DFER, ResEmoteNet
Ordre à la graine 2003, sans les 713 : ResMaskingNet, EmoNeXt, MSSTNet, LOGO-Former, ShuffViT-DFER, ResEmoteNet

## 3. Contrôle sur les matrices enregistrées (sept modèles, trois graines)

Part des images de test « surprise » répondues neutre ou joie (les images FFHQ forment 29,9 % de la classe).

| Modèle | 2001 | 2002 | 2003 |
|---|---|---|---|
| EmoNeXt | 29.1 % | 28.3 % | 29.6 % |
| FER-former | 29.9 % | 29.8 % | 30.1 % |
| LOGO-Former | 29.6 % | 29.8 % | 29.6 % |
| MSSTNet | 30.3 % | 30.2 % | 30.0 % |
| ResEmoteNet | 30.6 % | 30.2 % | 29.2 % |
| ResMaskingNet | 29.9 % | 29.8 % | 29.8 % |
| ShuffViT-DFER | 30.0 % | 29.8 % | 29.9 % |

## 4. RQ4 sur AffectNet (modèle par jeu limité aux 7 classes), avec et sans les images FFHQ déplacées

| Modèle | Gain, 13 206 images | Gain sans les images FFHQ déplacées | Différence |
|---|---|---|---|
| EmoNeXt | +0.86 | +0.75 | -0.11 |
| ResMaskingNet | +0.41 | +0.40 | -0.01 |
| ShuffViT-DFER | +1.16 | +1.18 | +0.03 |
| LOGO-Former | +1.89 | +1.92 | +0.04 |
| ResEmoteNet | +1.43 | +1.59 | +0.16 |

## 5. RQ2 : sensibilité à la graine d'EmoNeXt (bootstrap apparié, 100 000 tirages)

Les cinq autres modèles n'ont de poids que pour la graine 2003.

| Graine d'EmoNeXt | EmoNeXt devant ResMaskingNet : FER2013 / RAF-DB / AffectNet | Groupes 2 + 3 + 1 conservés sur les trois jeux |
|---|---|---|
| 2001 | 100.00 % / 88.3 % / 99.8 % | 99.79 % |
| 2002 | 100.00 % / 60.0 % / 95.0 % | 99.69 % |
| 2003 | 99.97 % / 84.2 % / 19.8 % | 99.78 % |

## 6. RQ4 : gain moyen sur FER2013 et RAF-DB, graine par graine

Valeurs enregistrées ; EmoNeXt réévalué (un recadrage, meilleure époque de validation des deux côtés).

| Groupe | 2001 | 2002 | 2003 | Trois graines |
|---|---|---|---|---|
| Trois modèles à règle égale (EmoNeXt, ResMaskingNet, ResEmoteNet) | +0.33 | -0.09 | -0.40 | -0.05 |
| ShuffViT-DFER et LOGO-Former | +1.59 | +1.49 | +1.40 | +1.49 |
| FER-former | -0.21 | +2.40 | +1.27 | +1.15 |
