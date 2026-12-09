"""Enchaine toutes les reevaluations par inference. Relancable apres une coupure :
les images deja traitees ne sont pas recalculees.

    & "python" -I "<ce fichier>"
"""
import msvcrt, os, subprocess, sys, time

ICI = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(ICI))
SORTIE = os.path.join(ICI, "predictions")
TOUS = "FER2013,RafDB,AffectNet"
GRAINES = [2001, 2002, 2003]

jobs = []
jobs += [("EmoNeXt", "spec", s, TOUS, "") for s in GRAINES]
jobs += [("EmoNeXt", "spec", s, "FER2013", "FER2013") for s in GRAINES]
autres = ["Shuffle", "ResEmoteNet", "MSSTNet", "LOGO-Former", "ResidualMaskingNetwork"]
jobs += [(m, "spec", 2003, TOUS, "") for m in autres]
jobs += [(m, "comb", 2003, TOUS, "") for m in autres if m != "MSSTNet"]  # pas de poids combines MSSTNet
jobs += [("EmoNeXt", "comb", s, TOUS, "") for s in GRAINES]
# second passage : modeles AffectNet a 8 classes, avec en plus le choix limite aux 7 classes communes
jobs += [("EmoNeXt", "spec", s, "AffectNet", "", "--sept") for s in GRAINES]
jobs += [(m, "spec", 2003, "AffectNet", "", "--sept") for m in autres]


def main():
    verrou = open(os.path.join(ICI, "verrou"), "w")
    try:
        msvcrt.locking(verrou.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        sys.exit("Une reevaluation tourne deja.")
    echecs = []
    with open(os.path.join(ICI, "journal_reevaluation.log"), "a", encoding="utf-8") as log:
        def note(texte):
            print(texte, flush=True)
            log.write(texte + "\n"); log.flush()

        for i, (m, v, s, ds, ten, *options) in enumerate(jobs, 1):
            note(f"[{time.strftime('%d/%m %H:%M:%S')}] tache {i}/{len(jobs)} : {m} {v} graine {s} {ds}"
                 + (" (dix recadrages)" if ten else "") + (" (7 classes)" if options else ""))
            cmd = [sys.executable, "-I", "-X", "utf8", "-u", os.path.join(ICI, "eval.py"), ROOT, SORTIE,
                   "--model", m, "--variant", v, "--seed", str(s), "--datasets", ds,
                   "--tencrop", ten, "--workers", "2", "--threads", "16", *options]
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            for ligne in p.stdout:
                if "Warning" not in ligne and "warnings.warn" not in ligne:
                    note("  " + ligne.rstrip())
            if p.wait() != 0:
                echecs.append(i)
                note(f"  ECHEC de la tache {i} (code {p.returncode})")
        note(f"[{time.strftime('%d/%m %H:%M:%S')}] TERMINE ; taches en echec : {echecs or 'aucune'}")


if __name__ == "__main__":
    main()
