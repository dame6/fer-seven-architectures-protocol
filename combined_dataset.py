"""Jeu de donnees combine pour RQ4 (voir protocole, section III.D).

Fusionne les ensembles d'ENTRAINEMENT de FER2013, RAF-DB et AffectNet en un
seul Dataset, restreint aux 7 categories emotionnelles de base partagees par
les trois sources. La categorie "contempt" (mepris), propre a AffectNet,
est exclue afin de conserver un espace de classes homogene.

Les ensembles de TEST restent volontairement separes (non fournis ici) :
chaque notebook doit continuer a evaluer le modele entraine sur ce jeu
combine sur les 3 ensembles de test originaux, un par un, pour rester
comparable aux resultats de RQ2.
"""

import os
from pathlib import Path

from PIL import Image
from torch.utils.data import ConcatDataset, Dataset

CANONICAL_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

RAFDB_FOLDER_TO_CANONICAL = {
    "1": "surprise", "2": "fear", "3": "disgust", "4": "happy",
    "5": "sad", "6": "angry", "7": "neutral",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".pgm"}


class _FlatLabeledDataset(Dataset):
    """(chemin_image, indice_classe_canonique) pour un dossier train/ donne.

    Les sous-dossiers dont le nom (en minuscule) n'a pas de correspondance
    dans `folder_to_canonical` sont ignores -- c'est ce mecanisme qui exclut
    "contempt" pour AffectNet.
    """

    def __init__(self, root, folder_to_canonical, transform=None):
        self.transform = transform
        self.samples = []
        root = Path(root)
        for folder in sorted(p.name for p in root.iterdir() if p.is_dir()):
            canonical = folder_to_canonical.get(folder.lower())
            if canonical is None:
                continue
            label = CANONICAL_CLASSES.index(canonical)
            class_dir = root / folder
            for fname in os.listdir(class_dir):
                if os.path.splitext(fname)[1].lower() in IMAGE_EXTENSIONS:
                    self.samples.append((str(class_dir / fname), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_combined_train_dataset(dataset_root, transform=None, verbose=True):
    """Construit le jeu de donnees combine (RQ4) a partir de `dataset_root`
    (chemin vers le dossier `dataset/` du projet, ex: "../dataset").

    `transform` est applique a chaque image PIL individuellement -- passez
    le meme `train_transform` que celui deja utilise par le notebook pour
    ses entrainements par-dataset, afin de garder un protocole comparable.

    Retourne un unique `torch.utils.data.Dataset` (ConcatDataset), utilisable
    directement dans un DataLoader.
    """
    dataset_root = Path(dataset_root)
    # Les dossiers AffectNet Train/anger et Test/Anger ont ete renommes en
    # "angry" sur le disque pour harmoniser avec FER2013/RAF-DB (voir
    # dataset/affectnet/archive (3)/{Train,Test}) -- un simple mapping
    # identite suffit donc desormais pour les trois sources.
    identity_map = {name: name for name in CANONICAL_CLASSES}

    sources = {
        "FER2013": (dataset_root / "FER2013" / "train", identity_map),
        "RafDB": (dataset_root / "RafDB" / "DATASET" / "train", RAFDB_FOLDER_TO_CANONICAL),
        "AffectNet": (dataset_root / "affectnet" / "archive (3)" / "Train", identity_map),
    }

    parts = []
    for name, (root, mapping) in sources.items():
        ds = _FlatLabeledDataset(root, mapping, transform=transform)
        if verbose:
            print(f"[combined] {name} : {len(ds)} images retenues (7 classes de base, contempt exclu si present)")
        parts.append(ds)

    combined = ConcatDataset(parts)
    if verbose:
        print(f"[combined] Total : {len(combined)} images, {len(CANONICAL_CLASSES)} classes : {CANONICAL_CLASSES}")
    return combined
