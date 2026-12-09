"""Detail des doublons EXACTS (md5) : copies train/test d'un meme jeu, etiquettes, copies internes.
    /opt/anaconda3/envs/fer/bin/python analyse/audit_doublons_exacts.py
"""
import collections, hashlib, json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_doublons as A


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def main():
    rows = A.lister()
    with Pool(8) as p:
        h = p.map(md5, [r[3] for r in rows], chunksize=64)
    by = collections.defaultdict(list)
    for r, m in zip(rows, h):
        by[m].append(r)
    S = {}
    for jeu in ["FER2013", "RAF-DB", "AffectNet"]:
        ntest = sum(1 for r in rows if r[0] == jeu and r[1] == "test")
        ntrain = sum(1 for r in rows if r[0] == jeu and r[1] == "train")
        tdup = same = diff = intest = intrain = 0
        for m, l in by.items():
            l = [x for x in l if x[0] == jeu]
            tr = [x for x in l if x[1] == "train"]; te = [x for x in l if x[1] == "test"]
            intest += max(len(te) - 1, 0); intrain += max(len(tr) - 1, 0)
            for t in te if tr else []:
                tdup += 1
                same += int(any(x[2] == t[2] for x in tr)); diff += int(not any(x[2] == t[2] for x in tr))
        S[jeu] = {"train": ntrain, "test": ntest, "test_avec_copie_exacte_dans_train": tdup,
                  "part_%": round(100 * tdup / ntest, 2), "meme_etiquette": same, "etiquette_differente": diff,
                  "copies_internes_test": intest, "copies_internes_train": intrain}
        print(jeu, S[jeu])
    for jeu in ["AffectNet", "FER2013"]:
        ex = [l for l in by.values() if any(x[0] == jeu and x[1] == "test" for x in l) and any(x[0] == jeu and x[1] == "train" for x in l)][:2]
        for l in ex:
            print([os.path.relpath(x[3], A.D) for x in l])
    from PIL import Image
    for j in ["FER2013", "RAF-DB", "AffectNet"]:
        r = [x for x in rows if x[0] == j][0]; im = Image.open(r[3]); print(j, im.size, im.mode)
    json.dump(S, open(A.OUT / "doublons_exacts.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
