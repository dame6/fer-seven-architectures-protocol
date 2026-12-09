"""Enchaine les entrainements (protocole section IV.B) : chaque notebook est
execute de bout en bout, une graine apres l'autre, sans intervention.

    caffeinate -dimsu /opt/anaconda3/envs/fer/bin/python run_all.py

- Graines : harmonisation.SEEDS (2001, 2002, 2003), transmises via FER_SEED.
- Ordre : graine 1 pour tous les modeles, puis graine 2, puis graine 3 (un
  tableau complet a une graine est disponible le plus tot possible).
- Reprise : un couple (modele, graine) est saute s'il a deja ses 3 resultats
  par dataset ET ses 3 resultats RQ4 (combine) dans results/. A l'interieur
  d'un notebook, resumable.py reprend a l'epoque ou il s'etait arrete.
- Un echec est consigne dans logs/ puis on passe au modele suivant ; il sera
  retente au prochain lancement de run_all.py.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from harmonisation import SEEDS  # noqa: E402
import results_io  # noqa: E402

# (dossier du notebook, nom utilise dans results/, variables d'environnement propres)
MODELS = [
    # FER_NUM_WORKERS : coeurs de chargement des images (sans effet sur le modele).
    # 4 pour les modeles limites par le chargement des images (224 px, augmentations
    # lourdes) ; 0 pour ceux limites par le GPU, ou le gain est nul et ou le mode
    # "fork" a provoque un blocage (LOGO-Former, 7 octobre 2026, voir journal).
    ("Shuffle", "Shuffle", {"FER_NUM_WORKERS": "4"}),
    ("FER-former", "FER-former", {"FER_NUM_WORKERS": "4"}),
    ("LOGO-Former", "LOGO-Former", {"FER_NUM_WORKERS": "0"}),
    ("ResEmoteNet", "ResEmoteNet", {"FER_NUM_WORKERS": "0"}),
    ("MSSTNET", "MSSTNet", {"FER_NUM_WORKERS": "0"}),
    # batch 64 -> 16 : 64 depasse les 8 Go de l'iMac M3 (consigne dans les resultats)
    ("MIMIC", "MIMIC", {"FER_BATCH_SIZE": "16"}),
    # Modeles lourds, lancables ici avec --models. Batch reduit a 16 sur l'iMac
    # (32 et 48 saturent les 8 Go) : ecart consigne dans les resultats et le journal.
    ("EmoNeXt-FER-Refined", "EmoNeXt", {"FER_BATCH_SIZE": "16", "FER_NUM_WORKERS": "0",
                                     "FER_TEST_BATCH_SIZE": "4"}),
    ("ResidualMaskingNetwork", "ResidualMaskingNetwork", {"FER_BATCH_SIZE": "16", "FER_NUM_WORKERS": "0"}),
    ("Latent-OFER", "Latent-OFER", {}),
]
# MIMIC retire provisoirement : perte NaN constatee au test fonctionnel du 1er octobre
# 2026 (voir JOURNAL_MODIFICATIONS.md) ; lancable a la main avec --models MIMIC.
DEFAULT_MODELS = ["Shuffle", "FER-former", "LOGO-Former", "ResEmoteNet", "MSSTNET"]

# Notebooks qui n'entrainent qu'UN jeu de donnees par execution (variable FER_DATASET)
# puis enchainent la section RQ4 : ils sont executes en 4 parties (un jeu, un jeu,
# un jeu, puis RQ4) sur une copie filtree du notebook, sans modifier ses cellules.
#   rq4_start   : indice de la premiere cellule de la section RQ4
#   rq4_drop    : cellules d'entrainement/evaluation par dataset, inutiles pour RQ4
PARTS = {
    "EmoNeXt-FER-Refined": {"datasets": ["FER2013", "RafDB", "AffectNet"],
                            "rq4_start": 25, "rq4_drop": [19, 20, 22, 23]},
    "ResidualMaskingNetwork": {"datasets": ["fer2013", "rafdb", "affectnet"],
                               "rq4_start": 25, "rq4_drop": [18, 19, 21, 22, 24]},
}

LOG_DIR = ROOT / "logs"
EXEC_DIR = ROOT / "executions"


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_DIR / "run_all.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def results_for(result_name, seed):
    """(nb resultats par dataset, nb resultats RQ4) enregistres pour cette graine."""
    per_dataset, combined = 0, 0
    for p in (ROOT / "results").glob(f"{result_name}__*__run*.json"):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if r.get("model") != result_name or r.get("seed") != seed:
            continue
        if (r.get("extra") or {}).get("trained_on") == "combined":
            combined += 1
        else:
            per_dataset += 1
    return per_dataset, combined


def is_done(result_name, seed):
    per_dataset, combined = results_for(result_name, seed)
    return per_dataset >= 3 and combined >= 3


# Chien de garde : un notebook dont l'arbre de processus ne consomme plus de CPU
# pendant STALL_MINUTES est considere comme bloque (cas observe le 7 octobre 2026 :
# LOGO-Former fige 6 h). Il est alors arrete puis relance ; resumable.py reprend a
# la derniere epoque terminee.
STALL_MINUTES = 20
STALL_MIN_CPU_SECONDS = 3.0
STALL_EXIT_CODE = -999
MAX_ATTEMPTS = 3


def _cpu_seconds(text):
    """Convertit le champ TIME de ps ([[jj-]hh:]mm:ss.cc) en secondes."""
    days, _, rest = text.strip().rpartition("-")
    parts = [float(x) for x in rest.split(":")]
    secs = 0.0
    for x in parts:
        secs = secs * 60 + x
    return secs + (float(days) * 86400 if days else 0.0)


def _tree_cpu_seconds(root_pid):
    """Temps CPU cumule du processus root_pid et de tous ses descendants."""
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,time="], capture_output=True, text=True).stdout
    children, cpu = {}, {}
    for line in out.splitlines():
        try:
            pid, ppid, t = line.split(None, 2)
            pid, ppid = int(pid), int(ppid)
        except ValueError:
            continue
        children.setdefault(ppid, []).append(pid)
        cpu[pid] = _cpu_seconds(t)
    total, stack = 0.0, [root_pid]
    while stack:
        pid = stack.pop()
        total += cpu.get(pid, 0.0)
        stack.extend(children.get(pid, []))
    return total


def filtered_notebook(folder, part):
    """Copie du notebook ne gardant que les cellules d'une partie ("dataset" ou "rq4")."""
    spec = PARTS[folder]
    nb = json.loads((ROOT / folder / "train_test.ipynb").read_text(encoding="utf-8"))
    if part == "rq4":
        keep = [i for i in range(len(nb["cells"])) if i not in spec["rq4_drop"]]
    else:
        keep = list(range(spec["rq4_start"]))
    nb["cells"] = [nb["cells"][i] for i in keep]
    out = EXEC_DIR / "_sources" / f"{folder}__{part}.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def run_notebook(folder, seed, extra_env, source=None, suffix=""):
    env = dict(os.environ, FER_SEED=str(seed), PYTORCH_ENABLE_MPS_FALLBACK="1", **extra_env)
    out_nb = EXEC_DIR / f"{folder}__seed{seed}{suffix}.ipynb"
    nb_log = LOG_DIR / f"{folder}__seed{seed}.log"
    cmd = [
        sys.executable, "-m", "papermill",
        str(source or (ROOT / folder / "train_test.ipynb")), str(out_nb),
        "--cwd", str(ROOT / folder),
        "--kernel", "fer",
        "--log-output", "--request-save-on-cell-execute",
    ]
    with open(nb_log, "a", encoding="utf-8") as f:
        f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} : {folder} graine {seed} {suffix} =====\n")
        f.flush()
        proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        last_cpu, last_progress = _tree_cpu_seconds(proc.pid), time.time()
        while proc.poll() is None:
            time.sleep(60)
            cpu = _tree_cpu_seconds(proc.pid)
            if cpu - last_cpu >= STALL_MIN_CPU_SECONDS:
                last_cpu, last_progress = cpu, time.time()
            elif time.time() - last_progress > STALL_MINUTES * 60:
                f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} : BLOQUE (aucune activite CPU "
                        f"depuis {STALL_MINUTES} min) -- arret force =====\n")
                f.flush()
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                return STALL_EXIT_CODE, nb_log
    return proc.returncode, nb_log


def run_with_retries(folder, seed, extra_env, source=None, suffix=""):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        code, nb_log = run_notebook(folder, seed, extra_env, source, suffix)
        if code != STALL_EXIT_CODE:
            break
        log(f"{folder} graine {seed}{suffix} : BLOQUE -- arret force, relance depuis le point de reprise "
            f"(tentative {attempt + 1}/{MAX_ATTEMPTS})")
    return code, nb_log


def run_in_parts(folder, result_name, seed, extra_env):
    """Un jeu de donnees par execution, puis RQ4 ; chaque partie deja faite est sautee."""
    code, nb_log = 0, LOG_DIR / f"{folder}__seed{seed}.log"
    for dataset in PARTS[folder]["datasets"]:
        if results_io.has_result(result_name, dataset, seed=seed):
            log(f"{folder} graine {seed} [{dataset}] : deja termine -- saute")
            continue
        log(f"{folder} graine {seed} [{dataset}] : lancement")
        code, nb_log = run_with_retries(folder, seed, dict(extra_env, FER_DATASET=dataset),
                                        filtered_notebook(folder, "dataset"), f"__{dataset}")
        if code != 0:
            return code, nb_log
    if results_for(result_name, seed)[1] < 3:
        log(f"{folder} graine {seed} [RQ4] : lancement")
        code, nb_log = run_with_retries(folder, seed, extra_env, filtered_notebook(folder, "rq4"), "__RQ4")
    return code, nb_log


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                        help="dossiers des modeles a lancer (defaut : les 6 modeles legers)")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--dry-run", action="store_true", help="affiche le plan sans rien lancer")
    args = parser.parse_args()

    LOG_DIR.mkdir(exist_ok=True)
    EXEC_DIR.mkdir(exist_ok=True)
    by_folder = {m[0]: m for m in MODELS}
    unknown = [m for m in args.models if m not in by_folder]
    if unknown:
        raise SystemExit(f"modeles inconnus : {unknown} (choix : {list(by_folder)})")

    log(f"Debut : modeles={args.models} graines={args.seeds}")
    failures = []
    for seed in args.seeds:
        for folder in args.models:
            _, result_name, extra_env = by_folder[folder]
            per_dataset, combined = results_for(result_name, seed)
            if per_dataset >= 3 and combined >= 3:
                log(f"{folder} graine {seed} : deja termine -- saute")
                continue
            if args.dry_run:
                log(f"{folder} graine {seed} : A LANCER (resultats deja la : {per_dataset} par dataset, {combined} RQ4)")
                continue
            log(f"{folder} graine {seed} : lancement (env {extra_env or '-'})")
            t0 = time.time()
            if folder in PARTS:
                code, nb_log = run_in_parts(folder, result_name, seed, extra_env)
            else:
                code, nb_log = run_with_retries(folder, seed, extra_env)
            hours = (time.time() - t0) / 3600
            if code == 0 and is_done(result_name, seed):
                log(f"{folder} graine {seed} : TERMINE en {hours:.1f} h")
            else:
                failures.append((folder, seed))
                log(f"{folder} graine {seed} : ECHEC (code {code}, {hours:.1f} h) -- voir {nb_log.name} ; "
                    "modele suivant. Relancer run_all.py reprendra ici.")

    log("Fin. " + (f"Echecs a relancer : {failures}" if failures else "Tout est termine."))


if __name__ == "__main__":
    main()
