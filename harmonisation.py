"""Reglages communs aux 9 notebooks (protocole, section IV.B).

- Graine : lue dans la variable d'environnement FER_SEED (fixee par run_all.py),
  sinon valeur par defaut du notebook. Les 3 graines du protocole sont SEEDS.
- Peripherique : CUDA (Colab) > MPS (GPU Apple) > CPU.
- Decoupage train/validation : stratifie, FIXE (SPLIT_SEED) et donc identique
  quelle que soit la graine d'entrainement. La meilleure epoque est choisie sur
  la validation ; le jeu de test n'est evalue qu'une seule fois, a la fin.
"""

import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import Subset

SEEDS = (2001, 2002, 2003)
SPLIT_SEED = 2001
VAL_FRACTION = 0.10


def get_seed(default):
    return int(os.environ.get("FER_SEED", default))


def get_batch_size(default):
    """Permet de reduire le batch via FER_BATCH_SIZE (memoire limitee) ; la valeur
    effective est enregistree dans les resultats."""
    return int(os.environ.get("FER_BATCH_SIZE", default))


def get_num_workers(default):
    """Nombre de processus de chargement des images (FER_NUM_WORKERS, fixe par
    run_all.py). N'affecte ni le modele ni les hyperparametres : seulement la
    preparation des images sur plusieurs coeurs pendant que le GPU calcule.

    Sur macOS, Python cree les processus en mode "spawn", qui ne retrouve pas les
    classes definies dans un notebook (StaticClipDataset, RemappedImageFolder...) :
    on passe en mode "fork" (copie du processus courant), qui les conserve."""
    n = int(os.environ.get("FER_NUM_WORKERS", default))
    if n > 0 and sys.platform == "darwin":
        import multiprocessing
        multiprocessing.set_start_method("fork", force=True)
    return n


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def stratified_split_indices(targets, val_fraction=VAL_FRACTION, seed=SPLIT_SEED):
    """Preleve la meme fraction de chaque classe pour la validation."""
    targets = np.asarray(targets)
    rng = np.random.RandomState(seed)
    train_idx, val_idx = [], []
    for c in np.unique(targets):
        idx_c = np.where(targets == c)[0]
        rng.shuffle(idx_c)
        n_val = max(1, int(round(len(idx_c) * val_fraction)))
        val_idx.extend(idx_c[:n_val].tolist())
        train_idx.extend(idx_c[n_val:].tolist())
    return sorted(train_idx), sorted(val_idx)


def train_val_split(train_view, eval_view, targets=None):
    """`train_view` et `eval_view` sont deux vues du MEME dossier d'entrainement
    (transformations d'entrainement / d'evaluation). Renvoie (train, val) :
    la validation utilise les transformations d'evaluation (sans augmentation)."""
    if targets is None:
        targets = train_view.targets
    train_idx, val_idx = stratified_split_indices(targets)
    return Subset(train_view, train_idx), Subset(eval_view, val_idx)
