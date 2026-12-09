# Images FFHQ « surprise » et « dégoût » jugées par des modèles qui n'ont jamais vu FFHQ

Contrôle postérieur aux résultats, inférence seule, graine 2003, un recadrage. Non repris dans l'article au 5 décembre 2026. Le « mépris » ne peut pas être testé : cette classe n'existe ni dans FER2013 ni dans RAF-DB.

## 1. Modèles entraînés sur RAF-DB

| Modèle | Classe | FFHQ : n | FFHQ : reconnue | Autres : n | Autres : reconnue | FFHQ : répondue neutre ou joie | Autres : répondue neutre ou joie |
|---|---|---|---|---|---|---|---|
| EmoNeXt | surprise | 574 | 72.0 % | 1346 | 55.1 % | 14.3 % | 27.5 % |
| EmoNeXt | dégoût | 47 | 25.5 % | 1201 | 35.6 % | 6.4 % | 13.4 % |
| ResMaskingNet | surprise | 574 | 72.0 % | 1346 | 55.1 % | 8.2 % | 21.2 % |
| ResMaskingNet | dégoût | 47 | 23.4 % | 1201 | 32.2 % | 14.9 % | 11.6 % |
| MSSTNet | surprise | 574 | 68.8 % | 1346 | 59.7 % | 3.7 % | 15.8 % |
| MSSTNet | dégoût | 47 | 8.5 % | 1201 | 17.1 % | 8.5 % | 15.7 % |
| ShuffViT-DFER | surprise | 574 | 73.0 % | 1346 | 52.6 % | 14.3 % | 29.1 % |
| ShuffViT-DFER | dégoût | 47 | 14.9 % | 1201 | 14.9 % | 27.7 % | 23.2 % |
| LOGO-Former | surprise | 574 | 80.3 % | 1346 | 64.1 % | 7.8 % | 20.0 % |
| LOGO-Former | dégoût | 47 | 25.5 % | 1201 | 34.6 % | 14.9 % | 15.4 % |
| ResEmoteNet | surprise | 574 | 66.0 % | 1346 | 45.5 % | 6.3 % | 21.1 % |
| ResEmoteNet | dégoût | 47 | 0.0 % | 1201 | 1.1 % | 12.8 % | 19.8 % |

## 2. Modèles entraînés sur FER2013

| Modèle | Classe | FFHQ : n | FFHQ : reconnue | Autres : n | Autres : reconnue | FFHQ : répondue neutre ou joie | Autres : répondue neutre ou joie |
|---|---|---|---|---|---|---|---|
| EmoNeXt | surprise | 574 | 33.4 % | 1346 | 23.8 % | 26.5 % | 48.0 % |
| EmoNeXt | dégoût | 47 | 0.0 % | 1201 | 5.1 % | 42.6 % | 36.0 % |
| ResMaskingNet | surprise | 574 | 26.8 % | 1346 | 18.7 % | 24.7 % | 43.6 % |
| ResMaskingNet | dégoût | 47 | 0.0 % | 1201 | 2.7 % | 29.8 % | 30.4 % |
| MSSTNet | surprise | 574 | 38.9 % | 1346 | 39.6 % | 24.6 % | 37.5 % |
| MSSTNet | dégoût | 47 | 0.0 % | 1201 | 2.2 % | 63.8 % | 44.8 % |
| ShuffViT-DFER | surprise | 574 | 0.9 % | 1346 | 12.2 % | 32.1 % | 34.5 % |
| ShuffViT-DFER | dégoût | 47 | 0.0 % | 1201 | 0.0 % | 36.2 % | 34.1 % |
| LOGO-Former | surprise | 574 | 44.9 % | 1346 | 33.8 % | 15.7 % | 32.3 % |
| LOGO-Former | dégoût | 47 | 0.0 % | 1201 | 1.8 % | 38.3 % | 40.5 % |
| ResEmoteNet | surprise | 574 | 7.7 % | 1346 | 16.9 % | 59.4 % | 48.8 % |
| ResEmoteNet | dégoût | 47 | 0.0 % | 1201 | 2.7 % | 61.7 % | 45.4 % |

## 3. Pour comparaison : modèles entraînés sur AffectNet

| Modèle | Classe | FFHQ : n | FFHQ : reconnue | Autres : n | Autres : reconnue | FFHQ : répondue neutre ou joie | Autres : répondue neutre ou joie |
|---|---|---|---|---|---|---|---|
| EmoNeXt | surprise | 574 | 2.8 % | 1346 | 70.5 % | 96.7 % | 1.5 % |
| EmoNeXt | dégoût | 47 | 2.1 % | 1201 | 52.7 % | 97.9 % | 1.0 % |
| ResMaskingNet | surprise | 574 | 0.7 % | 1346 | 69.3 % | 98.6 % | 0.5 % |
| ResMaskingNet | dégoût | 47 | 2.1 % | 1201 | 50.4 % | 97.9 % | 0.6 % |
| MSSTNet | surprise | 574 | 0.3 % | 1346 | 61.1 % | 99.5 % | 0.4 % |
| MSSTNet | dégoût | 47 | 0.0 % | 1201 | 48.0 % | 100.0 % | 0.3 % |
| ShuffViT-DFER | surprise | 574 | 0.0 % | 1346 | 66.8 % | 100.0 % | 0.0 % |
| ShuffViT-DFER | dégoût | 47 | 0.0 % | 1201 | 42.5 % | 100.0 % | 0.1 % |
| LOGO-Former | surprise | 574 | 0.3 % | 1346 | 60.8 % | 99.0 % | 0.0 % |
| LOGO-Former | dégoût | 47 | 0.0 % | 1201 | 48.2 % | 100.0 % | 0.2 % |
| ResEmoteNet | surprise | 574 | 2.4 % | 1346 | 52.7 % | 96.7 % | 0.4 % |
| ResEmoteNet | dégoût | 47 | 0.0 % | 1201 | 35.2 % | 100.0 % | 0.6 % |

## Lecture

- RAF-DB : les six modèles reconnaissent la surprise plus souvent sur les images FFHQ que sur les autres, et les prennent moins souvent pour neutre ou joie. Cela ne va pas dans le sens d'étiquettes « surprise » erronées et appuie l'explication par la source chez les modèles entraînés sur AffectNet.
- FER2013 : les résultats sont faibles sur les deux groupes et de sens variable selon le modèle ; ils ne permettent pas de conclure.
- Dégoût : seulement 47 images FFHQ ; à lire avec prudence.
- Limites : une seule graine ; aucune réannotation des images ; les images FFHQ peuvent différer des autres par leur qualité, ce qui peut les rendre plus faciles à reconnaître.
