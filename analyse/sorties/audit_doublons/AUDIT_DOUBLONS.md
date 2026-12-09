# Audit de doublons entre FER2013, RAF-DB et AffectNet (28/11/2026)

Scripts : `analyse/audit_doublons.py` (empreintes perceptuelles + vérification) et `analyse/audit_doublons_exacts.py` (copies exactes, md5). Durée : 11 s pour les 81 852 images (6 s d'empreintes sur 8 cœurs, le reste en comparaisons). Résultats bruts : `audit_doublons.json`, `doublons_exacts.json`, `exemples.json`.

**Méthode.** (1) Copies exactes : md5 du fichier. (2) Quasi-doublons : pHash 64 bits, distance de Hamming ≤ 10, puis corrélation croisée normalisée ≥ 0,95 entre vignettes 48×48 en niveaux de gris égalisées. Seuils heuristiques ; les paires n'ont pas été contrôlées visuellement une à une.

**Question.** Une image de test a-t-elle une copie dans l'ensemble d'entraînement ? (a) du même jeu (entraînement par jeu) ; (b) de l'entraînement combiné, tous jeux confondus (RQ4) ; (c) d'un des deux autres jeux seulement.

| Jeu (test) | Images de test | Copie exacte dans le train du même jeu | Quasi-doublon vérifié dans le train du même jeu | Quasi-doublon dans le train des **autres** jeux |
|---|---|---|---|---|
| FER2013 | 7 178 | 568 (7,9 %) | 738 (10,3 %) | 0 |
| RAF-DB | 3 068 | 0 | 38 (1,2 %) | 0 |
| AffectNet (Kaggle) | 14 518 | 1 688 (11,6 %) | 1 991 (13,7 %) | 5 (0,03 %) |

- Dans 97 à 99 % des copies exactes, l'étiquette est identique dans le train et le test (FER2013 : 552 sur 568 ; AffectNet : 1 671 sur 1 688). Les copies sont donc bénéfiques pour un modèle qui mémorise.
- Copies internes au train : 1 236 (FER2013), 2 (RAF-DB), 118 (AffectNet). Copies internes au test : 86, 1, 75.
- **Pas de fuite entre jeux** : aucune copie exacte, et 5 quasi-doublons seulement pour AffectNet. L'ensemble combiné de RQ4 n'est donc pas contaminé par un autre jeu.
- **Fuite à l'intérieur de FER2013 et d'AffectNet (variante Kaggle)** : elle touche tous les entraînements, par jeu comme combinés, puisque le train combiné contient le train du jeu.

**Inflation maximale possible de l'accuracy** (si toutes les images dupliquées étaient classées correctement ; l'effet réel est inférieur et n'est pas mesuré faute de prédictions enregistrées) :

| Jeu | Doublons exacts | Quasi-doublons |
|---|---|---|
| FER2013 | jusqu'à 2,4 à 3,5 points | jusqu'à 3,2 à 4,6 points |
| RAF-DB | 0 | jusqu'à 0,3 point |
| AffectNet | jusqu'à 3,7 à 5,5 points | jusqu'à 4,5 à 6,6 points |

(Bornes calculées avec l'accuracy du meilleur et du pire modèle par jeu.)
