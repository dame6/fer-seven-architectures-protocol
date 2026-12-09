"""Sauvegarde standardisee des resultats d'entrainement pour l'etude comparative.

Chaque appel a save_result() cree un NOUVEAU fichier JSON (jamais d'ecrasement),
numerote automatiquement par lancement (run_number) pour un couple
(modele, dataset) donne : on peut ainsi relancer un meme modele/dataset
plusieurs fois (differentes seeds, sessions Colab, etc.) et retrouver
l'historique complet de tous les lancements dans results/.
"""

import json
import time
from pathlib import Path

# Sur Colab, results_io.py tourne depuis une copie LOCALE du projet (disque de
# la VM, pour eviter de surcharger Drive en I/O pendant l'entrainement -- voir
# la cellule d'amorce de chaque notebook). Les resultats doivent malgre tout
# persister sur Drive d'une session a l'autre : la cellule d'amorce fixe donc
# cette variable vers le dossier `results/` du projet sur Drive avant tout
# appel a save_result(). En local (hors Colab), elle reste a None et on
# retombe sur le dossier `results/` a cote de ce fichier.
RESULTS_DIR_OVERRIDE = None


def _results_dir():
    d = Path(RESULTS_DIR_OVERRIDE) if RESULTS_DIR_OVERRIDE else Path(__file__).resolve().parent / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d


def next_run_number(model: str, dataset: str) -> int:
    """Nombre de lancements deja enregistres pour ce (modele, dataset), +1."""
    d = _results_dir()
    nums = []
    for p in d.glob(f"{model}__{dataset}__run*.json"):
        try:
            nums.append(int(p.stem.split("__run")[1].split("__")[0]))
        except (IndexError, ValueError):
            pass
    return (max(nums) + 1) if nums else 1


def has_result(model: str, dataset: str, seed: int = None, combined: bool = False) -> bool:
    """Vrai si un lancement a deja ete enregistre pour ce (modele, dataset).

    Sert a sauter automatiquement, apres une coupure, les datasets deja termines
    au lieu de tout reentrainer. Avec `seed`, seuls les lancements de CETTE graine
    comptent (sinon les graines 2 et 3 seraient sautees). `combined` distingue les
    resultats RQ4 (extra.trained_on == "combined") des entrainements par dataset.
    """
    for p in _results_dir().glob(f"{model}__{dataset}__run*.json"):
        try:
            with open(p, encoding="utf-8") as f:
                record = json.load(f)
        except (OSError, ValueError):
            continue
        is_combined = (record.get("extra") or {}).get("trained_on") == "combined"
        if is_combined != combined:
            continue
        if seed is not None and record.get("seed") != seed:
            continue
        return True
    return False


def save_result(
    model: str,
    dataset: str,
    accuracy: float,
    f1_macro: float = None,
    f1_weighted: float = None,
    num_classes: int = None,
    class_names=None,
    confusion_matrix=None,
    per_class=None,
    epochs: int = None,
    minutes: float = None,
    seed: int = None,
    extra: dict = None,
):
    """Enregistre un nouveau lancement dans results/<modele>__<dataset>__run<NNN>__<horodatage>.json.

    Ne modifie jamais un fichier existant : chaque appel = un nouveau fichier,
    ce qui conserve l'historique de tous les lancements (utile pour les
    executions repetees avec plusieurs graines aleatoires, section IV.B du
    protocole).
    """
    run_number = next_run_number(model, dataset)
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    def _to_native(x):
        if x is None:
            return None
        if hasattr(x, "tolist"):
            return x.tolist()
        return x

    record = {
        "model": model,
        "dataset": dataset,
        "run_number": run_number,
        "timestamp": timestamp,
        "seed": seed,
        "epochs": epochs,
        "minutes": minutes,
        "num_classes": num_classes,
        "class_names": list(class_names) if class_names is not None else None,
        "accuracy": float(accuracy) if accuracy is not None else None,
        "f1_macro": float(f1_macro) if f1_macro is not None else None,
        "f1_weighted": float(f1_weighted) if f1_weighted is not None else None,
        "confusion_matrix": _to_native(confusion_matrix),
        "per_class": _to_native(per_class),
        "extra": extra or {},
    }

    fname = _results_dir() / f"{model}__{dataset}__run{run_number:03d}__{timestamp}.json"
    with open(fname, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2, default=str)

    print(f"[results] {model} / {dataset} -- lancement n°{run_number} enregistre -> {fname.name}")
    return fname
