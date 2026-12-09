"""Liste, image par image, les images de test qui ont un doublon dans un jeu d'entrainement.
Meme methode et memes seuils que analyse/audit_doublons.py, qui ne conservait que les totaux.
Sortie : doublons_test.tsv ; les totaux sont compares a ceux de l'audit d'origine."""
import json, os, sys
from multiprocessing import Pool

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(ICI))
import audit_doublons as A


def main():
    rows = A.lister()
    with Pool(4) as p:
        res = p.map(A.empreinte, [r[3] for r in rows], chunksize=64)
    md5 = np.array([r[0] for r in res])
    bits = np.stack([r[1] for r in res]).astype(np.float32)
    th = np.stack([r[2] for r in res]).reshape(len(rows), -1).astype(np.float32)
    th -= th.mean(1, keepdims=True)
    th /= np.linalg.norm(th, axis=1, keepdims=True) + 1e-9
    jeu = np.array([r[0] for r in rows]); part = np.array([r[1] for r in rows]); lab = np.array([r[2] for r in rows])
    ref = json.load(open(A.OUT / "audit_doublons.json", encoding="utf-8"))["resultats"]
    comb = (part == "train") & (lab != "contempt")
    lignes = ["jeu\timage\texact_meme\texact_combine\tproche_meme\tproche_combine"]
    for cible in ["FER2013", "RAF-DB", "AffectNet"]:
        te = np.where((jeu == cible) & (part == "test"))[0]
        flags = []
        for nom, masque in [("train du meme jeu", (jeu == cible) & (part == "train")), ("train combine (3 jeux)", comb)]:
            tr = np.where(masque)[0]
            mm = set(md5[tr])
            exact = np.array([md5[i] in mm for i in te])
            proche = np.zeros(len(te), bool)
            B = bits[tr]
            for s in range(0, len(te), 1000):
                idx = te[s:s + 1000]
                ham = 64 - (bits[idx] @ B.T + (1 - bits[idx]) @ (1 - B).T)
                for k, i in enumerate(idx):
                    c = np.where(ham[k] <= A.SEUIL_HAMMING)[0]
                    if len(c) and (th[tr[c]] @ th[i]).max() >= A.SEUIL_NCC:
                        proche[s + k] = True
            r = ref[f"test {cible} vs {nom}"]
            print(f"{cible:9s} {nom:24s} exacts {exact.sum()} (audit {r['doublons_exacts_md5']})  "
                  f"proches {proche.sum()} (audit {r['quasi_doublons_verifies']})", flush=True)
            flags += [exact, proche]
        em, pm, ec, pc = flags
        for k, i in enumerate(te):
            rel = os.path.basename(os.path.dirname(rows[i][3])) + "/" + os.path.basename(rows[i][3])
            lignes.append(f"{cible}\t{rel}\t{int(em[k])}\t{int(ec[k])}\t{int(pm[k])}\t{int(pc[k])}")
    open(os.path.join(ICI, "doublons_test.tsv"), "w", encoding="utf-8", newline="").write("\n".join(lignes) + "\n")


if __name__ == "__main__":
    main()
