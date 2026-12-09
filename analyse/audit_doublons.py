"""Audit de doublons entre FER2013, RAF-DB et AffectNet (axe 6.1 du document d'amelioration).

Question : une image de TEST (d'un des trois jeux) a-t-elle un quasi-doublon dans l'ENSEMBLE
D'ENTRAINEMENT COMBINE (union des trains des trois jeux, 7 classes, RQ4) ? Et pour chaque jeu
pris seul : un quasi-doublon dans son propre train (fuite pour l'entrainement par jeu) ?

Methode (deux etapes, pour limiter les faux positifs, frequents sur des visages recadres) :
  1. candidats : distance de Hamming <= SEUIL_HAMMING entre empreintes perceptuelles pHash 64 bits ;
  2. verification : correlation croisee normalisee (NCC) >= SEUIL_NCC entre vignettes 48x48 en
     niveaux de gris, apres egalisation de contraste. Un candidat qui passe les deux tests est
     compte comme quasi-doublon ; on compte aussi les doublons exacts (md5 du fichier).

    nice -n 10 /opt/anaconda3/envs/fer/bin/python analyse/audit_doublons.py
"""
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "dataset"
OUT = ROOT / "analyse" / "sorties" / "audit_doublons"
OUT.mkdir(parents=True, exist_ok=True)
SEUIL_HAMMING = 10
SEUIL_NCC = 0.95
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".pgm"}
RAF = {"1": "surprise", "2": "fear", "3": "disgust", "4": "happy", "5": "sad", "6": "angry", "7": "neutral"}
SYN = {"anger": "angry", "happiness": "happy", "sadness": "sad"}

SOURCES = [  # (jeu, partition, dossier)
    ("FER2013", "train", D / "FER2013" / "train"), ("FER2013", "test", D / "FER2013" / "test"),
    ("RAF-DB", "train", D / "RafDB" / "DATASET" / "train"), ("RAF-DB", "test", D / "RafDB" / "DATASET" / "test"),
    ("AffectNet", "train", D / "affectnet" / "archive (3)" / "Train"),
    ("AffectNet", "test", D / "affectnet" / "archive (3)" / "Test"),
]


def lister():
    rows = []
    for jeu, part, root in SOURCES:
        for cls in sorted(p.name for p in root.iterdir() if p.is_dir()):
            lab = RAF.get(cls, cls.lower()) if jeu == "RAF-DB" else SYN.get(cls.lower(), cls.lower())
            for f in sorted(os.listdir(root / cls)):
                if os.path.splitext(f)[1].lower() in EXT:
                    rows.append((jeu, part, lab, str(root / cls / f)))
    return rows


def empreinte(path):
    with open(path, "rb") as fh:
        md5 = hashlib.md5(fh.read()).hexdigest()
    im = Image.open(path).convert("L")
    g32 = np.asarray(im.resize((32, 32), Image.LANCZOS), dtype=np.float64)
    low = dctn(g32, norm="ortho")[:8, :8]
    bits = (low > np.median(low.flatten()[1:])).flatten()  # on ignore le terme continu
    th = np.asarray(ImageOps.equalize(im.resize((48, 48), Image.LANCZOS)), dtype=np.uint8)
    return md5, bits, th


def main():
    t0 = time.time()
    rows = lister()
    print(f"{len(rows)} images listees en {time.time()-t0:.0f} s", flush=True)
    with Pool(os.cpu_count()) as p:
        res = []
        for i, r in enumerate(p.imap(empreinte, [r[3] for r in rows], chunksize=64)):
            res.append(r)
            if (i + 1) % 10000 == 0:
                print(f"  {i+1} empreintes, {time.time()-t0:.0f} s", flush=True)
    md5 = np.array([r[0] for r in res])
    bits = np.stack([r[1] for r in res]).astype(np.float32)
    thumbs = np.stack([r[2] for r in res]).reshape(len(rows), -1).astype(np.float32)
    thumbs -= thumbs.mean(1, keepdims=True)
    thumbs /= np.linalg.norm(thumbs, axis=1, keepdims=True) + 1e-9
    jeu = np.array([r[0] for r in rows]); part = np.array([r[1] for r in rows]); lab = np.array([r[2] for r in rows])
    print(f"empreintes terminees en {time.time()-t0:.0f} s", flush=True)

    in_comb = (part == "train") & (lab != "contempt")  # ensemble d'entrainement combine (RQ4)
    S = {"n_images": {f"{j} {p}": int(((jeu == j) & (part == p)).sum()) for j in ["FER2013", "RAF-DB", "AffectNet"] for p in ["train", "test"]},
         "seuils": {"hamming": SEUIL_HAMMING, "ncc": SEUIL_NCC}, "resultats": {}}
    exemples = []
    for cible in ["FER2013", "RAF-DB", "AffectNet"]:
        te = np.where((jeu == cible) & (part == "test"))[0]
        for nom, masque in [("train du meme jeu", (jeu == cible) & (part == "train")),
                            ("train combine (3 jeux)", in_comb),
                            ("train combine, autres jeux seulement", in_comb & (jeu != cible))]:
            tr = np.where(masque)[0]
            n_exact = n_cand = n_dup = n_dup_samelab = 0
            dups = set(); mm = set(md5[tr])
            n_exact = int(sum(m in mm for m in md5[te]))
            B = bits[tr]
            for s in range(0, len(te), 1000):
                idx = te[s:s + 1000]
                ham = 64 - (bits[idx] @ B.T + (1 - bits[idx]) @ (1 - B).T)  # distance de Hamming
                for k, i in enumerate(idx):
                    c = np.where(ham[k] <= SEUIL_HAMMING)[0]
                    if len(c) == 0:
                        continue
                    n_cand += 1
                    ncc = thumbs[tr[c]] @ thumbs[i]
                    j = int(np.argmax(ncc))
                    if ncc[j] >= SEUIL_NCC:
                        dups.add(int(i))
                        n_dup_samelab += int(lab[tr[c[j]]] == lab[i])
                        if len(exemples) < 400 and nom == "train combine (3 jeux)":
                            exemples.append((int(i), int(tr[c[j]]), float(ncc[j]), float(ham[k, c[j]])))
            S["resultats"][f"test {cible} vs {nom}"] = {
                "n_test": int(len(te)), "doublons_exacts_md5": n_exact, "candidats_phash": int(n_cand),
                "quasi_doublons_verifies": len(dups), "part_%": round(100 * len(dups) / len(te), 2),
                "meme_etiquette": int(n_dup_samelab)}
            print(f"test {cible:9s} vs {nom:38s}: md5={n_exact:4d} candidats={n_cand:5d} verifies={len(dups):4d} ({100*len(dups)/len(te):.2f} %)", flush=True)
    # doublons internes au train combine (information)
    S["temps_s"] = round(time.time() - t0)
    json.dump(S, open(OUT / "audit_doublons.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    json.dump([{"test": rows[a][3], "train": rows[b][3], "ncc": n, "hamming": h,
                "jeu_test": rows[a][0], "jeu_train": rows[b][0], "etq_test": rows[a][2], "etq_train": rows[b][2]}
               for a, b, n, h in exemples], open(OUT / "exemples.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"termine en {S['temps_s']} s")


if __name__ == "__main__":
    main()
