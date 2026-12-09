"""Compare chaque reevaluation (predictions/*.tsv) au resultat enregistre pendant l'entrainement
(results/*.json) : precision, et nombre minimal d'images dont la prediction differe."""
import collections, csv, glob, json, os

ICI = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(ICI))
CANON = {"1": "surprise", "2": "fear", "3": "disgust", "4": "happy", "5": "sad", "6": "angry", "7": "neutral",
         "happiness": "happy", "sadness": "sad", "anger": "angry"}


def canon(s):
    return CANON.get(s.lower(), s.lower())


def ds_key(d):
    s = d.lower()
    return "FER2013" if "fer" in s else "RafDB" if "raf" in s else "AffectNet"


def enregistres():
    out = {}
    for f in glob.glob(os.path.join(ROOT, "results", "*.json")):
        r = json.load(open(f, encoding="utf-8"))
        v = "comb" if (r.get("extra") or {}).get("trained_on") == "combined" else "spec"
        k = (r["model"], v, r["seed"], ds_key(r["dataset"]))
        assert k not in out, k
        out[k] = r
    return out


def lire(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def main():
    R = enregistres()
    lignes = ["# Contrôle : réévaluation (PC, CPU) contre résultats enregistrés (iMac, MPS)", "",
              "| Modèle | Variante | Graine | Jeu | Recadrages | Images | Enregistré | Réévalué | Écart (pts) | Prédictions différentes (min.) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for path in sorted(glob.glob(os.path.join(ICI, "predictions", "*.tsv"))):
        if path.endswith("__7cl.tsv"):
            continue
        parts = os.path.basename(path)[:-4].split("__")
        m, v, s, d = parts[0], parts[1], int(parts[2][4:]), parts[3]
        ten = len(parts) > 4
        rows = lire(path)
        assert len({r["image"] for r in rows}) == len(rows), path
        r = R[(m, v, s, d)]
        # EmoNeXt par jeu a ete teste avec dix recadrages ; tous les autres cas avec un seul
        reference_ten = m == "EmoNeXt" and v == "spec"
        for col in ["pred_ten" if ten else "pred_single"]:
            comparable = (col == "pred_ten") == reference_ten
            acc = 100 * sum(x[col] == x["label"] for x in rows) / len(rows)
            mine = collections.Counter((x["label"], x[col]) for x in rows)
            diff = "matrice non enregistrée"
            if r["confusion_matrix"]:
                names = [canon(c) for c in r["class_names"]]
                rec = collections.Counter({(names[i], names[j]): n for i, line in enumerate(r["confusion_matrix"])
                                           for j, n in enumerate(line) if n})
                assert sum(rec.values()) == len(rows), (path, sum(rec.values()), len(rows))
                vrai_a, vrai_b = collections.Counter(), collections.Counter()
                for (a, _), n in mine.items():
                    vrai_a[a] += n
                for (a, _), n in rec.items():
                    vrai_b[a] += n
                assert vrai_a == vrai_b, (path, vrai_a, vrai_b)
                diff = sum(abs(mine[k] - rec[k]) for k in set(mine) | set(rec)) // 2
            lignes.append(f"| {m} | {v} | {s} | {d} | {10 if col == 'pred_ten' else 1} | {len(rows)} | "
                          f"{r['accuracy']:.2f}{'' if comparable else ' (10 recadrages)'} | {acc:.2f} | {acc - r['accuracy']:+.2f} | "
                          f"{diff if comparable else 'sans objet'} |")
    texte = "\n".join(lignes) + "\n"
    open(os.path.join(ICI, "controle.md"), "w", encoding="utf-8").write(texte)
    print(texte)


if __name__ == "__main__":
    main()
