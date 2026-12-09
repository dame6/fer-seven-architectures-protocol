# Analyses complémentaires (relecture)

Généré par `analyse/stats_complementaires.js` à partir des 126 fichiers de `results/`.

## 1. RQ4 : gain de l'entraînement combiné, avec correction de Holm (7 modèles)

| Modèle | Δ FER2013 | Δ RAF-DB | Δ AffectNet | Δ moyen | p | p (Holm) |
|---|---|---|---|---|---|---|
| EmoNeXt | -0.13 | -0.15 | +1.80 | +0.51 | 0.4961 | 0.7148 |
| ResMaskingNet | +0.19 | -0.54 | +1.43 | +0.36 | 0.3125 | 0.7148 |
| MSSTNet | +0.90 | +0.49 | +2.35 | +1.25 | 0.0078 | 0.0391 |
| ShuffViT-DFER | +1.22 | +1.99 | +2.27 | +1.82 | 0.0039 | 0.0273 |
| LOGO-Former | +0.79 | +1.98 | +2.56 | +1.78 | 0.0039 | 0.0273 |
| ResEmoteNet | +0.50 | -0.45 | +2.63 | +0.90 | 0.2383 | 0.7148 |
| FER-former | +0.84 | +1.47 | +7.52 | +3.27 | 0.0195 | 0.0781 |

- Tous modèles, trois jeux : 49/63 différences positives, Δ moyen +1.41, p = 4.9e-10
- Tous modèles, FER2013 + RAF-DB : 28/42 différences positives, Δ moyen +0.65, p = 5.3e-4
- Sans EmoNeXt (procédure de test différente), trois jeux : 44/54 différences positives, Δ moyen +1.56, p = 7.8e-10
- Sans EmoNeXt, FER2013 + RAF-DB : 26/36 différences positives, Δ moyen +0.78, p = 1.6e-4

## 2. AffectNet : part maximale du gain imputable à la classe « mépris »

Un modèle entraîné à 8 classes peut répondre « mépris » sur une image d'une autre classe ; cela compte comme une erreur, alors que le modèle combiné (7 classes) ne le peut pas.

| Modèle | Images hors mépris prédites « mépris » (%) | Gain combiné (pts) | Gain minimal si toutes ces images avaient été justes (pts) |
|---|---|---|---|
| EmoNeXt | 2.72 | +1.80 | -0.92 |
| ResMaskingNet | 2.51 | +1.43 | -1.08 |
| MSSTNet | 1.92 | +2.35 | +0.44 |
| ShuffViT-DFER | 2.94 | +2.27 | -0.67 |
| LOGO-Former | 2.73 | +2.56 | -0.17 |
| ResEmoteNet | 3.12 | +2.63 | -0.49 |
| FER-former | 3.82 | +7.52 | +3.70 |

Images de test AffectNet hors mépris : 13206.

## 3. RQ2 : Friedman sur 3 blocs (un par jeu, moyenne des graines)

χ² = 17.14, ddl = 6, p = 0.0088 ; W de Kendall = 0.952.

## 4. RQ3 : comparaison avec une valeur par modèle (n = 2 contre 5)

| Jeu | Moyenne vidéo | Moyenne statique | Écart | Meilleur vidéo − meilleur statique | p exact (Mann-Whitney) |
|---|---|---|---|---|---|
| FER2013 | 67.35 | 66.06 | +1.29 | -4.69 | 0.857 |
| RAF-DB | 83.72 | 82.72 | +1.00 | -3.11 | 0.857 |
| AffectNet | 68.73 | 66.48 | +2.24 | -2.98 | 0.857 |

La plus petite valeur p bilatérale possible avec 2 contre 5 est 2/21 = 0,095.

## 5. F1 par classe (moyenne des graines) : moyenne et étendue entre modèles

| Jeu | Classe | F1 moyen | min | max | étendue |
|---|---|---|---|---|---|
| FER2013 | angry | 58.4 | 50.6 | 65.8 | 15.2 |
| FER2013 | disgust | 54.5 | 31.9 | 72.3 | 40.4 |
| FER2013 | fear | 48.1 | 33.1 | 57.0 | 23.9 |
| FER2013 | happy | 86.0 | 79.6 | 89.8 | 10.2 |
| FER2013 | neutral | 62.8 | 54.7 | 69.2 | 14.5 |
| FER2013 | sad | 54.5 | 46.9 | 60.9 | 14.0 |
| FER2013 | surprise | 78.6 | 73.4 | 83.5 | 10.1 |
| RAF-DB | surprise | 82.9 | 79.0 | 87.1 | 8.1 |
| RAF-DB | fear | 59.9 | 54.3 | 66.6 | 12.2 |
| RAF-DB | disgust | 52.0 | 34.6 | 65.6 | 31.0 |
| RAF-DB | happy | 92.8 | 90.5 | 94.6 | 4.2 |
| RAF-DB | sad | 79.2 | 71.2 | 86.0 | 14.8 |
| RAF-DB | angry | 74.0 | 66.3 | 82.3 | 16.0 |
| RAF-DB | neutral | 80.0 | 75.1 | 85.2 | 10.1 |
| AffectNet | angry | 53.6 | 41.5 | 60.7 | 19.3 |
| AffectNet | contempt | 64.3 | 54.8 | 70.1 | 15.4 |
| AffectNet | disgust | 47.2 | 31.5 | 56.3 | 24.8 |
| AffectNet | fear | 50.7 | 31.1 | 59.2 | 28.1 |
| AffectNet | happy | 91.4 | 89.4 | 92.4 | 3.0 |
| AffectNet | neutral | 82.1 | 80.0 | 83.2 | 3.2 |
| AffectNet | sad | 64.8 | 47.2 | 73.8 | 26.6 |
| AffectNet | surprise | 47.6 | 41.4 | 54.1 | 12.7 |

### Rappel du dégoût sur FER2013 (%)

EmoNeXt 68.8 ; ResMaskingNet 64.6 ; MSSTNet 61.6 ; ShuffViT-DFER 45.9 ; LOGO-Former 29.1 ; ResEmoteNet 50.8 ; FER-former 23.1

## 6. Borne d'inflation due aux doublons : d(1 − A)/(1 − d)

d : fraction du test ayant une copie dans le train ; A : accuracy mesurée. La borne suppose toutes les copies bien classées.

| Jeu | d (exact / quasi) | A max / A min | borne exacte (pts) | borne quasi (pts) |
|---|---|---|---|---|
| FER2013 | 7.9 % / 10.3 % | 72.5 / 59.7 | 2.4 à 3.5 | 3.2 à 4.6 |
| RAF-DB | 0.0 % / 1.2 % | 87.6 / 78.5 | 0.0 à 0.0 | 0.2 à 0.3 |
| AffectNet | 11.6 % / 13.7 % | 72.0 / 58.4 | 3.7 à 5.5 | 4.4 à 6.6 |
