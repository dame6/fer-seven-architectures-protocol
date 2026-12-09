"""Tests de McNemar exacts sur les predictions image par image de la reevaluation.
RQ2 : modeles par jeu compares deux a deux (graine 2003, un seul recadrage), Holm sur les 45 tests
(15 paires x 3 jeux), avec et sans les images de test ayant une copie exacte dans le train du meme jeu.
RQ4 : modele combine contre modele par jeu, par modele et par jeu (graine 2003 ; EmoNeXt : 3 graines
separement), Holm sur les tests FER2013 et RAF-DB. Sortie : mcnemar.md."""
import itertools, os, sys

from scipy.stats import binomtest

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
from verifier import canon, lire  # noqa: E402

DS = ["FER2013", "RafDB", "AffectNet"]
JEU = {"FER2013": "FER2013", "RafDB": "RAF-DB", "AffectNet": "AffectNet"}
MODELS = ["EmoNeXt", "ResidualMaskingNetwork", "MSSTNet", "Shuffle", "LOGO-Former", "ResEmoteNet"]
NOM = {"ResidualMaskingNetwork": "ResMaskingNet", "Shuffle": "ShuffViT-DFER"}
nom = lambda m: NOM.get(m, m)
DUP = {(r["jeu"], r["image"]): r for r in lire(os.path.join(ICI, "doublons_test.tsv"))}
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))


def pred(m, v, s, d):
    return {r["image"]: (r["label"], r["pred_single"]) for r in
            lire(os.path.join(ICI, "predictions", f"{m}__{v}__seed{s}__{d}.tsv"))}


def mcnemar(a, b, images):
    """a, b : dictionnaires image -> (vraie classe, prediction). Renvoie (gain de b sur a, seul a, seul b, p)."""
    n01 = n10 = 0
    for i in images:
        assert canon(a[i][0]) == canon(b[i][0])
        x = canon(a[i][1]) == canon(a[i][0])
        y = canon(b[i][1]) == canon(b[i][0])
        n10 += x and not y
        n01 += y and not x
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return 100 * (n01 - n10) / len(images), n10, n01, p


def holm(ps):
    ordre = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, courant = [0] * len(ps), 0
    for rang, i in enumerate(ordre):
        courant = max(courant, min(1, (len(ps) - rang) * ps[i]))
        adj[i] = courant
    return adj


P("# Tests de McNemar exacts (analyses postérieures aux résultats)\n")
for sans in (False, True):
    P(f"## RQ2 : paires de modèles par jeu, graine 2003{', sans les copies exactes' if sans else ''}\n")
    lignes = []
    for d in DS:
        L = {m: pred(m, "spec", 2003, d) for m in MODELS}
        images = list(L[MODELS[0]])
        if sans:
            images = [i for i in images if DUP[(JEU[d], i)]["exact_meme"] == "0"]
        for a, b in itertools.combinations(MODELS, 2):
            gain, n10, n01, p = mcnemar(L[b], L[a], images)  # gain de a sur b
            lignes.append((d, a, b, len(images), gain, n01, n10, p))
    adj = holm([l[-1] for l in lignes])
    P("| Jeu | A | B | n | A - B (pts) | seul A juste | seul B juste | p | p (Holm, 45) |")
    P("|---|---|---|---|---|---|---|---|---|")
    for l, q in zip(lignes, adj):
        d, a, b, n, g, x, y, p = l
        P(f"| {JEU[d]} | {nom(a)} | {nom(b)} | {n} | {g:+.2f} | {x} | {y} | {p:.2g} | {q:.2g} |")
    sig = sum(q < 0.05 for q in adj)
    P(f"\nPaires significatives après Holm : {sig}/45.")
    P("Non significatives : " + "; ".join(f"{JEU[l[0]]} {nom(l[1])}/{nom(l[2])} ({l[4]:+.2f}, p Holm {q:.2g})"
                                          for l, q in zip(lignes, adj) if q >= 0.05) + "\n")

P("## RQ4 : combiné contre par jeu, FER2013 et RAF-DB (7 classes)\n")
lignes = []
for m in ["EmoNeXt", "ResidualMaskingNetwork", "ResEmoteNet", "Shuffle", "LOGO-Former"]:
    for s in ([2001, 2002, 2003] if m == "EmoNeXt" else [2003]):
        for d in ["FER2013", "RafDB"]:
            a, b = pred(m, "spec", s, d), pred(m, "comb", s, d)
            assert set(a) == set(b), (m, s, d)
            gain, n10, n01, p = mcnemar(a, b, list(a))
            lignes.append((m, s, d, gain, p))
adj = holm([l[-1] for l in lignes])
P("| Modèle | Graine | Jeu | Gain du combiné (pts) | p | p (Holm) |")
P("|---|---|---|---|---|---|")
for (m, s, d, g, p), q in zip(lignes, adj):
    P(f"| {nom(m)} | {s} | {JEU[d]} | {g:+.2f} | {p:.2g} | {q:.2g} |")
open(os.path.join(ICI, "mcnemar.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
