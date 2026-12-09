"""Source des images dans la variante d'AffectNet, et sensibilite a la graine des resultats par
reechantillonnage (analyses posterieures aux resultats, 5 decembre 2026). Sortie : sources.md.

Les noms de fichiers distinguent les images issues de FFHQ. A l'entrainement elles ne figurent que
dans « joie » et « neutre » ; le test en contient aussi sous « surprise », « mepris » et « degout »."""
import os, sys

import numpy as np
from scipy.stats import rankdata

ICI = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(ICI))
sys.path.insert(0, ICI)
from verifier import canon, enregistres, lire  # noqa: E402

M = ["EmoNeXt", "ResidualMaskingNetwork", "MSSTNet", "Shuffle", "LOGO-Former", "ResEmoteNet"]
NOM = {"ResidualMaskingNetwork": "ResMaskingNet", "Shuffle": "ShuffViT-DFER"}
nom = lambda m: NOM.get(m, m)
SEEDS = [2001, 2002, 2003]
graines = lambda m: SEEDS if m == "EmoNeXt" else [2003]
E = enregistres()
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))


def pred(m, v, s, d, suffixe=""):
    return lire(os.path.join(ICI, "predictions", f"{m}__{v}__seed{s}__{d}{suffixe}.tsv"))


def deplacee(r):
    return "ffhq" in r["image"].lower() and canon(r["label"]) not in ("happy", "neutral")


def acc(rows, col="pred_single"):
    return 100 * sum(canon(r[col]) == canon(r["label"]) for r in rows) / len(rows)


def part(rows, classes, col="pred_single"):
    return 100 * sum(canon(r[col]) in classes for r in rows) / len(rows)


P("# Source des images dans la variante d'AffectNet (analyse postérieure aux résultats)\n")
base = os.path.join(ROOT, "dataset", "affectnet", "archive (3)")
P("## 1. Images FFHQ par dossier\n")
P("| Découpage | Classe | Images | FFHQ |")
P("|---|---|---|---|")
for split in ("Train", "Test"):
    for c in sorted(os.listdir(os.path.join(base, split)), key=str.lower):
        f = os.listdir(os.path.join(base, split, c))
        P(f"| {split} | {c} | {len(f)} | {sum('ffhq' in x.lower() for x in f)} |")

P("\n## 2. Images de test FFHQ hors « joie » et « neutre » (713), modèles aux poids conservés\n")
P("| Modèle | Graine | Surprise FFHQ reconnue | Surprise autre reconnue | FFHQ répondues neutre ou joie : surprise / mépris / dégoût | Surprise→neutre : tout / sans FFHQ | Accuracy : tout / sans les 713 | Écart |")
P("|---|---|---|---|---|---|---|---|")
sans = {}
for m in M:
    for s in graines(m):
        rows = pred(m, "spec", s, "AffectNet")
        assert sum(map(deplacee, rows)) == 713
        g = lambda c, ff: [r for r in rows if canon(r["label"]) == c and ("ffhq" in r["image"].lower()) == ff]
        sf, sa = g("surprise", True), g("surprise", False)
        assert (len(sf), len(g("contempt", True)), len(g("disgust", True))) == (574, 92, 47)
        reste = [r for r in rows if not deplacee(r)]
        sans[(m, s)] = acc(reste)
        nj = " / ".join(f"{part(g(c, True), ('neutral', 'happy')):.1f}" for c in ("surprise", "contempt", "disgust"))
        P(f"| {nom(m)} | {s} | {acc(sf):.1f} % | {acc(sa):.1f} % | {nj} % | "
          f"{part(sf + sa, ('neutral',)):.1f} / {part(sa, ('neutral',)):.1f} % | {acc(rows):.2f} / {acc(reste):.2f} | {acc(reste) - acc(rows):+.2f} |")
ordre = sorted(M, key=lambda m: -sans[(m, 2003)])
complet = sorted(M, key=lambda m: -acc(pred(m, "spec", 2003, "AffectNet")))
P(f"\nOrdre à la graine 2003, test complet : {', '.join(map(nom, complet))}")
P(f"Ordre à la graine 2003, sans les 713 : {', '.join(map(nom, ordre))}")

P("\n## 3. Contrôle sur les matrices enregistrées (sept modèles, trois graines)\n")
P("Part des images de test « surprise » répondues neutre ou joie (les images FFHQ forment 29,9 % de la classe).\n")
P("| Modèle | 2001 | 2002 | 2003 |")
P("|---|---|---|---|")
for m in sorted({k[0] for k in E}):
    v = []
    for s in SEEDS:
        r = E[(m, "spec", s, "AffectNet")]
        noms = [canon(c) for c in r["class_names"]]
        ligne = r["confusion_matrix"][noms.index("surprise")]
        v.append(100 * (ligne[noms.index("neutral")] + ligne[noms.index("happy")]) / sum(ligne))
    P(f"| {nom(m)} | " + " | ".join(f"{x:.1f} %" for x in v) + " |")

P("\n## 4. RQ4 sur AffectNet (modèle par jeu limité aux 7 classes), avec et sans les images FFHQ déplacées\n")
P("| Modèle | Gain, 13 206 images | Gain sans les images FFHQ déplacées | Différence |")
P("|---|---|---|---|")
for m in M:
    if m == "MSSTNet":
        continue
    v = []
    for s in graines(m):
        a = {r["image"]: r for r in pred(m, "spec", s, "AffectNet", "__7cl") if r["label"] != "contempt"}
        b = {r["image"]: r for r in pred(m, "comb", s, "AffectNet")}
        assert a.keys() == b.keys()
        k = [i for i in a if not deplacee(a[i])]
        v.append((acc(list(b.values())) - acc(list(a.values()), "pred_7"), acc([b[i] for i in k]) - acc([a[i] for i in k], "pred_7")))
    x, y = np.mean(v, axis=0)
    P(f"| {nom(m)} | {x:+.2f} | {y:+.2f} | {y - x:+.2f} |")

P("\n## 5. RQ2 : sensibilité à la graine d'EmoNeXt (bootstrap apparié, 100 000 tirages)\n")
P("Les cinq autres modèles n'ont de poids que pour la graine 2003.\n")
P("| Graine d'EmoNeXt | EmoNeXt devant ResMaskingNet : FER2013 / RAF-DB / AffectNet | Groupes 2 + 3 + 1 conservés sur les trois jeux |")
P("|---|---|---|")
for s in SEEDS:
    rng = np.random.default_rng(2026)
    rangs, devant = [], []
    for d in ("FER2013", "RafDB", "AffectNet"):
        L = [{r["image"]: int(canon(r["pred_single"]) == canon(r["label"])) for r in pred(m, "spec", s if m == "EmoNeXt" else 2003, d)} for m in M]
        V = np.array([[x[i] for x in L] for i in sorted(L[0])])
        motifs, n = np.unique(V, axis=0, return_counts=True)
        A = rng.multinomial(len(V), n / len(V), size=100_000) @ motifs / len(V)
        rangs.append(rankdata(-A, axis=1))
        devant.append(100 * (A[:, 0] > A[:, 1]).mean())
    tout = np.ones(100_000, bool)
    for R in rangs:
        tout &= (R[:, :2] <= 2).all(axis=1) & ((R[:, 2:5] >= 3) & (R[:, 2:5] <= 5)).all(axis=1) & (R[:, 5] == 6)
    P(f"| {s} | {devant[0]:.2f} % / {devant[1]:.1f} % / {devant[2]:.1f} % | {100 * tout.mean():.2f} % |")

P("\n## 6. RQ4 : gain moyen sur FER2013 et RAF-DB, graine par graine\n")
P("Valeurs enregistrées ; EmoNeXt réévalué (un recadrage, meilleure époque de validation des deux côtés).\n")


def gain(m, s):
    g = []
    for d in ("FER2013", "RafDB"):
        if m == "EmoNeXt":
            g.append(acc(pred(m, "comb", s, d)) - acc(pred(m, "spec", s, d)))
        else:
            g.append(E[(m, "comb", s, d)]["accuracy"] - E[(m, "spec", s, d)]["accuracy"])
    return np.mean(g)


P("| Groupe | 2001 | 2002 | 2003 | Trois graines |")
P("|---|---|---|---|---|")
for titre, groupe in (("Trois modèles à règle égale (EmoNeXt, ResMaskingNet, ResEmoteNet)", ["EmoNeXt", "ResidualMaskingNetwork", "ResEmoteNet"]),
                      ("ShuffViT-DFER et LOGO-Former", ["Shuffle", "LOGO-Former"]),
                      ("FER-former", ["FER-former"])):
    v = [np.mean([gain(m, s) for m in groupe]) for s in SEEDS]
    P(f"| {titre} | " + " | ".join(f"{x:+.2f}" for x in v) + f" | {np.mean(v):+.2f} |")

open(os.path.join(ICI, "sources.md"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("\n".join(out))
