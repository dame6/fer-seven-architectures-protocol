"""Solidite de deux conclusions de l'article (controle posterieur aux resultats, 5 decembre 2026).
1. RQ4 : valeurs p du tableau V avec les neuf differences, puis avec FER2013 et RAF-DB seuls.
2. RQ2 : McNemar EmoNeXt contre ResMaskingNet selon la graine d'EmoNeXt, avec et sans copies exactes.
Sortie : controle_conclusions.md."""
import itertools, os, sys

import numpy as np
from scipy.stats import binomtest, wilcoxon

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
from verifier import canon, enregistres, lire  # noqa: E402

E = enregistres()
M = ["EmoNeXt", "ResidualMaskingNetwork", "MSSTNet", "Shuffle", "LOGO-Former", "ResEmoteNet", "FER-former"]
SIX = M[:6]
NOM = {"ResidualMaskingNetwork": "ResMaskingNet", "Shuffle": "ShuffViT-DFER"}
nom = lambda m: NOM.get(m, m)
SEEDS = [2001, 2002, 2003]
DS = ["FER2013", "RafDB", "AffectNet"]
JEU = {"FER2013": "FER2013", "RafDB": "RAF-DB", "AffectNet": "AffectNet"}
DUP = {(r["jeu"], r["image"]): r for r in lire(os.path.join(ICI, "doublons_test.tsv"))}
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))


def pred(m, v, s, d):
    return lire(os.path.join(ICI, "predictions", f"{m}__{v}__seed{s}__{d}.tsv"))


def juste(rows):
    return {r["image"]: canon(r["pred_single"]) == canon(r["label"]) for r in rows}


def accuracy(m, v, s, d):
    if m == "EmoNeXt":
        return 100 * np.mean(list(juste(pred(m, v, s, d)).values()))
    return E[(m, v, s, d)]["accuracy"]


def affectnet_7(m, s):
    """Modele AffectNet par jeu : images des sept classes communes, repondre « mepris » = erreur."""
    if m == "EmoNeXt":
        rows = [r for r in pred(m, "spec", s, "AffectNet") if canon(r["label"]) != "contempt"]
        return 100 * np.mean(list(juste(rows).values()))
    r = E[(m, "spec", s, "AffectNet")]
    noms = [canon(c) for c in r["class_names"]]
    C = np.array(r["confusion_matrix"])
    i = [k for k, c in enumerate(noms) if c != "contempt"]
    return 100 * np.diag(C)[i].sum() / C[i].sum()


def holm(ps):
    ordre = np.argsort(ps)
    adj, courant = np.zeros(len(ps)), 0
    for rang, i in enumerate(ordre):
        courant = max(courant, min(1, (len(ps) - rang) * ps[i]))
        adj[i] = courant
    return adj


P("# Solidité de deux conclusions (contrôle postérieur aux résultats)\n")
P("## 1. RQ4 : tests de Wilcoxon du tableau V, avec et sans AffectNet (Holm sur sept modèles)\n")
l9, l6 = [], []
for m in M:
    d6 = [accuracy(m, "comb", s, d) - accuracy(m, "spec", s, d) for d in ("FER2013", "RafDB") for s in SEEDS]
    d3 = [accuracy(m, "comb", s, "AffectNet") - affectnet_7(m, s) for s in SEEDS]
    l9.append((np.mean(d6 + d3), wilcoxon(d6 + d3).pvalue))
    l6.append((np.mean(d6), sum(x > 0 for x in d6), wilcoxon(d6).pvalue))
q9, q6 = holm([x[-1] for x in l9]), holm([x[-1] for x in l6])
P("| Modèle | Gain, 9 différences | p | p (Holm) | Gain, FER2013 et RAF-DB | Positifs sur 6 | p | p (Holm) |")
P("|---|---|---|---|---|---|---|---|")
for m, a, x, b, y in zip(M, l9, q9, l6, q6):
    P(f"| {nom(m)} | {a[0]:+.2f} | {a[1]:.3f} | {x:.3f} | {b[0]:+.2f} | {b[1]} | {b[2]:.3f} | {y:.3f} |")
P(f"\nPlus petite valeur corrigée atteignable avec six différences et sept tests : {7 * 2 / 2 ** 6:.3f}.\n")

P("## 2. RQ2 : McNemar exact, EmoNeXt (un recadrage) contre ResMaskingNet (graine 2003), Holm sur 45 tests\n")
P("| Graine d'EmoNeXt | Images | Paires significatives sur 45 | FER2013 : écart / p (Holm) | RAF-DB | AffectNet |")
P("|---|---|---|---|---|---|")
for s in SEEDS:
    L = {m: {d: juste(pred(m, "spec", s if m == "EmoNeXt" else 2003, d)) for d in DS} for m in SIX}
    for sans in (False, True):
        ps, cles, gains = [], [], []
        for d in DS:
            images = list(L["EmoNeXt"][d])
            if sans:
                images = [i for i in images if DUP[(JEU[d], i)]["exact_meme"] == "0"]
            for a, b in itertools.combinations(SIX, 2):
                x = sum(L[a][d][i] and not L[b][d][i] for i in images)
                y = sum(L[b][d][i] and not L[a][d][i] for i in images)
                ps.append(binomtest(x, x + y, 0.5).pvalue)
                cles.append((d, a, b))
                gains.append(100 * (x - y) / len(images))
        q = holm(ps)
        cases = [f"{g:+.2f} / {h:.2g}" for (d, a, b), g, h in zip(cles, gains, q) if (a, b) == ("EmoNeXt", "ResidualMaskingNetwork")]
        P(f"| {s} | {'sans les copies exactes' if sans else 'toutes'} | {int((q < 0.05).sum())} | " + " | ".join(cases) + " |")

open(os.path.join(ICI, "controle_conclusions.md"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("\n".join(out))
