"""Point de reprise pour resister aux coupures de connexion/session Colab.

Contrairement a results_io.py (qui persiste les RESULTATS FINAUX -- un
nouveau fichier par lancement, jamais ecrase, pour garder l'historique de
tous les runs), ce module gere un UNIQUE etat d'entrainement "en cours" par
(modele, dataset) : il est ECRASE a chaque epoque et supprime une fois
l'entrainement termine. C'est un point de reprise, pas un historique.

Utilisation typique dans une boucle d'entrainement :

    ckpt = load_checkpoint("ResEmoteNet", "FER2013")
    start_epoch = 0
    if ckpt is not None:
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Reprise a l'epoch {start_epoch}")

    for epoch in range(start_epoch, EPOCHS):
        ... entrainement de l'epoch ...
        save_checkpoint("ResEmoteNet", "FER2013", epoch, model, optimizer,
                         extra={"best_val_acc": best_val_acc, "patience_counter": patience_counter})

    clear_checkpoint("ResEmoteNet", "FER2013")  # entrainement termine avec succes
"""

import os
from pathlib import Path

import torch

# Fixe par la cellule d'amorce Colab vers un dossier LEGER sur Drive (un seul
# fichier .pt par entrainement EN COURS, pas d'accumulation) -- persiste donc
# entre deux sessions Colab, contrairement au disque local de la VM.
CHECKPOINT_DIR_OVERRIDE = None


def _checkpoint_dir():
    d = Path(CHECKPOINT_DIR_OVERRIDE) if CHECKPOINT_DIR_OVERRIDE else Path(__file__).resolve().parent / "checkpoints_resume"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _checkpoint_path(model_name, dataset_name):
    safe = f"{model_name}__{dataset_name}".replace(" ", "_").replace("/", "-")
    # Un point de reprise par graine (FER_SEED, fixee par run_all.py) : on ne
    # reprend jamais l'entrainement d'une graine avec le modele d'une autre.
    if os.environ.get("FER_SEED"):
        safe += f"__seed{os.environ['FER_SEED']}"
    return _checkpoint_dir() / f"{safe}.pt"


def save_checkpoint(model_name, dataset_name, epoch, model, optimizer, extra=None):
    """Ecrase le point de reprise existant pour ce (modele, dataset)."""
    path = _checkpoint_path(model_name, dataset_name)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "extra": extra or {},
        },
        path,
    )


def load_checkpoint(model_name, dataset_name, map_location=None):
    """Retourne le point de reprise, ou None s'il n'y en a pas."""
    path = _checkpoint_path(model_name, dataset_name)
    if not path.exists():
        return None
    print(f"[resumable] Point de reprise trouve : {path.name}")
    # weights_only=False : fichiers produits localement par nos propres notebooks
    # (source de confiance). Depuis PyTorch 2.6, le mode par defaut refuse par
    # exemple les scalaires numpy que contient le point de reprise d'EmoNeXt.
    return torch.load(path, map_location=map_location, weights_only=False)


def clear_checkpoint(model_name, dataset_name):
    """A appeler une fois l'entrainement termine avec succes (apres save_result)."""
    path = _checkpoint_path(model_name, dataset_name)
    if path.exists():
        path.unlink()
