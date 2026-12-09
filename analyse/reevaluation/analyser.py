"""Analyses tirees de la reevaluation par inference (predictions/*.tsv, doublons_test.tsv)
et des resultats enregistres (results/*.json). Sortie : analyses.md. Toutes sont posterieures
a la connaissance des resultats."""
import glob, itertools, json, os, sys

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.metrics import f1_score

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
from verifier import canon, ds_key, enregistres, lire  # noqa: E402

R = enregistres()
SEEDS = [2001, 2002, 2003]
DS = ["FER2013", "RafDB", "AffectNet"]
MODELS = ["EmoNeXt", "ResidualMaskingNetwork", "MSSTNet", "Shuffle", "LOGO-Former", "ResEmoteNet", "FER-former"]
NOM = {"ResidualMaskingNetwork": "ResMaskingNet", "Shuffle": "ShuffViT-DFER"}
AVEC_POIDS = MODELS[:6]
# meme regle de selection et meme part des images pour le modele par jeu et le modele combine
COHERENTS = ["EmoNeXt", "ResidualMaskingNetwork", "ResEmoteNet", "FER-former"]
AUTRES = ["MSSTNet", "Shuffle", "LOGO-Former"]
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))
nom = lambda m: NOM.get(m, m)


def pred(m, v, s, d, suffixe=""):
    return lire(os.path.join(ICI, "predictions", f"{m}__{v}__seed{s}__{d}{suffixe}.tsv"))


def acc(rows, col="pred_single"):
    return 100 * sum(r[col] == r["label"] for r in rows) / len(rows)


def f1m(rows, col="pred_single"):
    y = [r["label"] for r in rows]
    return 100 * f1_score(y, [r[col] for r in rows], average="macro", labels=sorted(set(y)), zero_division=0)


def ms(a):
    return f"{np.mean(a):.2f} ± {np.std(a, ddof=1):.2f}" if len(a) > 1 else f"{a[0]:.2f}"


def spec_ref(m, s, d):
    """Predictions du modele par jeu dans sa procedure de test de reference."""
    if m == "EmoNeXt" and d == "FER2013":
        return pred(m, "spec", s, d, "__ten"), "pred_ten"
    return pred(m, "spec", s, d), "pred_single"


def graines(m):
    return SEEDS if m == "EmoNeXt" else [2003]


# 1. PrivateTest
P("# Analyses de la réévaluation par inférence\n")
P("## 1. FER2013 : PublicTest et PrivateTest séparés (modèle par jeu)\n")
P("EmoNeXt : dix recadrages, trois graines. Autres modèles : graine 2003.\n")
P("| Modèle | Test complet (7 178) | PublicTest (3 589) | PrivateTest (3 589) |")
P("|---|---|---|---|")
publie = {"EmoNeXt": 73.34, "ResidualMaskingNetwork": 74.14, "ResEmoteNet": 79.79}
for m in AVEC_POIDS:
    v = {k: [] for k in ("all", "PublicTest", "PrivateTest")}
    for s in graines(m):
        rows, col = spec_ref(m, s, "FER2013")
        v["all"].append(acc(rows, col))
        for part in ("PublicTest", "PrivateTest"):
            sub = [r for r in rows if r["image"].split("/")[1].startswith(part + "_")]
            assert len(sub) == 3589, (m, part, len(sub))
            v[part].append(acc(sub, col))
    P(f"| {nom(m)} | {ms(v['all'])} | {ms(v['PublicTest'])} | {ms(v['PrivateTest'])} |")
    if m in publie:
        publie[m] = (publie[m], np.mean(v["PrivateTest"]), v["PrivateTest"])
P("\nÉcart au chiffre publié sur PrivateTest :")
for m, (p, obtenu, vals) in publie.items():
    texte = f"- {nom(m)} : publié {p:.2f}, obtenu {obtenu:.2f}, écart {obtenu - p:+.2f}"
    if len(vals) == 3:
        h = 4.302653 * np.std(vals, ddof=1) / np.sqrt(3)
        texte += f" ; IC 95 % de l'écart [{obtenu - p - h:+.2f} ; {obtenu - p + h:+.2f}]"
    P(texte)

# 2. Doublons
dup = {(r["jeu"], r["image"]): r for r in lire(os.path.join(ICI, "doublons_test.tsv"))}
J = {"FER2013": "FER2013", "RafDB": "RAF-DB", "AffectNet": "AffectNet"}
P("\n## 2. Effet mesuré des doublons avec le jeu d'entraînement du même jeu (modèle par jeu)\n")
P("EmoNeXt : moyenne des trois graines (FER2013 : dix recadrages ; autres jeux : un recadrage). Autres : graine 2003.\n")
P("| Modèle | Jeu | Doublons | n doublons | Accuracy complète | sur les doublons | sans les doublons | Écart | F1 macro complet | F1 macro sans doublons |")
P("|---|---|---|---|---|---|---|---|---|---|")
effets = {}
for d, kind in [("FER2013", "exact"), ("FER2013", "proche"), ("AffectNet", "exact"), ("AffectNet", "proche"), ("RafDB", "proche")]:
    for m in AVEC_POIDS:
        v = []
        for s in graines(m):
            rows, col = spec_ref(m, s, d)
            flag = [dup[(J[d], r["image"])][kind + "_meme"] == "1" for r in rows]
            dd = [r for r, f in zip(rows, flag) if f]
            nd = [r for r, f in zip(rows, flag) if not f]
            v.append((acc(rows, col), acc(dd, col), acc(nd, col), f1m(rows, col), f1m(nd, col)))
        a = np.mean(v, axis=0)
        effets.setdefault((d, kind), []).append(a[0] - a[2])
        P(f"| {nom(m)} | {J[d]} | {'exacts' if kind == 'exact' else 'quasi-doublons'} | {len(dd)} | {a[0]:.2f} | {a[1]:.2f} | {a[2]:.2f} | {a[0] - a[2]:+.2f} | {a[3]:.2f} | {a[4]:.2f} |")
P("")
for (d, kind), e in effets.items():
    P(f"- {J[d]}, {kind} : écart de {min(e):.2f} à {max(e):.2f} point(s)")
P("\nClassement sans les doublons (accuracy), graine 2003 pour tous :")
for d in ["FER2013", "AffectNet"]:
    for kind in ("exact", "proche"):
        sc = []
        for m in AVEC_POIDS:
            rows, col = spec_ref(m, 2003, d)
            sc.append((acc([r for r in rows if dup[(J[d], r["image"])][kind + "_meme"] == "0"], col), acc(rows, col), nom(m)))
        P(f"- {J[d]} ({kind}) sans doublons : " + " > ".join(f"{n} {a:.2f}" for a, _, n in sorted(sc, reverse=True)))
        P(f"- {J[d]} complet, même graine : " + " > ".join(f"{n} {b:.2f}" for _, b, n in sorted(sc, key=lambda x: -x[1])))


# 3. EmoNeXt avec un seul recadrage
P("\n## 3. EmoNeXt par jeu avec un seul recadrage central (même procédure que les autres modèles)\n")
P("| Jeu | Dix recadrages (enregistré) acc / F1 | Un recadrage (PC) acc / F1 | ResMaskingNet acc / F1 |")
P("|---|---|---|---|")
unique = {}
for d in DS:
    ten = [R[("EmoNeXt", "spec", s, d)] for s in SEEDS]
    one = [pred("EmoNeXt", "spec", s, d) for s in SEEDS]
    unique[d] = [acc(r) for r in one]
    res = [R[("ResidualMaskingNetwork", "spec", s, d)] for s in SEEDS]
    P(f"| {J[d]} | {np.mean([r['accuracy'] for r in ten]):.2f} / {np.mean([r['f1_macro'] for r in ten]):.2f} | "
      f"{ms(unique[d])} / {ms([f1m(r) for r in one])} | {np.mean([r['accuracy'] for r in res]):.2f} / {np.mean([r['f1_macro'] for r in res]):.2f} |")


def table(mono):
    T = np.zeros((9, 7))
    for i, (d, s) in enumerate(itertools.product(DS, SEEDS)):
        for j, m in enumerate(MODELS):
            T[i, j] = unique[d][SEEDS.index(s)] if mono and m == "EmoNeXt" else R[(m, "spec", s, d)]["accuracy"]
    return T


for mono in (False, True):
    T = table(mono)
    T3 = T.reshape(3, 3, 7).mean(1)
    f3 = friedmanchisquare(*T3.T); f9 = friedmanchisquare(*T.T)
    toutes = sum(np.all(T[:, a] > T[:, b]) or np.all(T[:, b] > T[:, a]) for a, b in itertools.combinations(range(7), 2))
    P(f"\n{'Un recadrage' if mono else 'Dix recadrages (référence)'} pour EmoNeXt : Friedman 3 blocs χ² = {f3.statistic:.2f}, p = {f3.pvalue:.4f}, "
      f"W = {f3.statistic / 18:.3f} ; 9 blocs χ² = {f9.statistic:.2f}, p = {f9.pvalue:.1e}, W = {f9.statistic / 54:.3f} ; "
      f"paires gagnées dans les 9 blocs : {toutes}/21 ; EmoNeXt > ResMaskingNet dans {int(np.sum(T[:, 0] > T[:, 1]))}/9 blocs")
    P("Rang moyen par jeu (moyennes des graines) : " + ", ".join(
        f"{nom(m)} {np.mean([1 + np.sum(T3[k] > T3[k, j]) for k in range(3)]):.2f}" for j, m in enumerate(MODELS)))
    P("EmoNeXt moins ResMaskingNet par jeu : " + ", ".join(f"{J[d]} {T3[k, 0] - T3[k, 1]:+.2f}" for k, d in enumerate(DS)))


# 4. RQ4
def sept(r):
    """Accuracy d'un modele AffectNet a 8 classes sur les images des 7 classes communes."""
    c = [canon(x) for x in r["class_names"]]
    m = np.array(r["confusion_matrix"]); k = [i for i, x in enumerate(c) if x != "contempt"]
    return 100 * sum(m[i, i] for i in k) / m[k].sum()


def paire(m, s, d, ancien=False):
    """(par jeu, combine), en points."""
    if m == "EmoNeXt" and not ancien:
        a = pred(m, "spec", s, d)
        a = [r for r in a if r["label"] != "contempt"]
        return acc(a), acc(pred(m, "comb", s, d))
    a = R[(m, "spec", s, d)]
    return (sept(a) if d == "AffectNet" else a["accuracy"]), R[(m, "comb", s, d)]["accuracy"]


def holm(p):
    o = np.argsort(p); res = np.empty(len(p)); prec = 0
    for k, i in enumerate(o):
        prec = max(prec, min(1, (len(p) - k) * p[i])); res[i] = prec
    return res


for ancien in (True, False):
    D = {m: np.array([[paire(m, s, d, ancien)[1] - paire(m, s, d, ancien)[0] for s in SEEDS] for d in DS]) for m in MODELS}
    p = np.array([wilcoxon(D[m].ravel()).pvalue for m in MODELS]); adj = holm(p)
    P("\n## 4a. RQ4, valeurs d'origine (contrôle)" if ancien else
      "\n## 4b. RQ4 avec EmoNeXt comparable : un recadrage et époque choisie sur validation des deux côtés")
    P("\n| Modèle | Δ FER2013 | Δ RAF-DB | Δ AffectNet | Δ moyen | différences positives | p | p (Holm) |")
    P("|---|---|---|---|---|---|---|---|")
    for j, m in enumerate(MODELS):
        P(f"| {nom(m)} | " + " | ".join(f"{D[m][k].mean():+.2f}" for k in range(3)) +
          f" | {D[m].mean():+.2f} | {int((D[m] > 0).sum())}/9 | {p[j]:.4f} | {adj[j]:.4f} |")
    for label, grp in [("Tous", MODELS), ("Même règle de sélection (4 modèles)", COHERENTS), ("Combiné avec les images de validation (3 modèles)", AUTRES),
                       ("Sans EmoNeXt", MODELS[1:])]:
        for dsl, idx in [("FER2013 + RAF-DB", [0, 1]), ("trois jeux", [0, 1, 2])]:
            x = np.concatenate([D[m][idx].ravel() for m in grp])
            P(f"- {label}, {dsl} : Δ moyen {x.mean():+.2f}, {int((x > 0).sum())}/{len(x)} positives, Wilcoxon p = {wilcoxon(x).pvalue:.1e}")
    if not ancien:
        P("\nEmoNeXt, différences par graine (2001, 2002, 2003) :")
        for k, d in enumerate(DS):
            P(f"- {J[d]} : " + ", ".join(f"{x:+.2f}" for x in D["EmoNeXt"][k]) +
              " ; par jeu " + ", ".join(f"{paire('EmoNeXt', s, d)[0]:.2f}" for s in SEEDS) +
              " ; combiné " + ", ".join(f"{paire('EmoNeXt', s, d)[1]:.2f}" for s in SEEDS))

P("\n## 4c. RQ4 sur les images de test sans doublon exact avec le jeu combiné\n")
P("EmoNeXt : trois graines, un recadrage. Autres : graine 2003 (pas de poids combinés pour MSSTNet ni FER-former).\n")
P("| Modèle | Jeu | Gain sur le test comparé | Gain sans doublons |")
P("|---|---|---|---|")
for m in ["EmoNeXt", "ResidualMaskingNetwork", "Shuffle", "LOGO-Former", "ResEmoteNet"]:
    for d in ["FER2013", "AffectNet"]:
        g = []
        for s in graines(m):
            a = {r["image"]: r for r in pred(m, "spec", s, d) if r["label"] != "contempt"}
            b = {r["image"]: r for r in pred(m, "comb", s, d)}
            assert a.keys() == b.keys()
            keep = [k for k in a if dup[(J[d], k)]["exact_combine"] == "0"]
            g.append((acc(list(b.values())) - acc(list(a.values())), acc([b[k] for k in keep]) - acc([a[k] for k in keep])))
        g = np.mean(g, axis=0)
        P(f"| {nom(m)} | {J[d]} | {g[0]:+.2f} | {g[1]:+.2f} |")

# 5. AffectNet : choix limite aux 7 classes communes
if len(glob.glob(os.path.join(ICI, "predictions", "*__7cl.tsv"))) == 8:
    P("\n## 5. RQ4 sur AffectNet : modèle par jeu limité aux 7 classes communes au moment du test\n")
    P("Meilleur score hors « mépris » du modèle à 8 classes, sur les 13 206 images. EmoNeXt : trois graines. Autres : graine 2003.\n")
    P("« Sans doublons » : gain (limité à 7) sur les images sans copie exacte dans le jeu combiné ; pas de prédictions combinées pour MSSTNet.\n")
    P("| Modèle | Prédictions « mépris » (%) | Par jeu, 8 sorties | Par jeu, limité à 7 | Combiné | Gain (8 sorties) | Gain (limité à 7) | Sans doublons |")
    P("|---|---|---|---|---|---|---|---|")
    for m in AVEC_POIDS:
        v = []; sd = []
        for s in graines(m):
            rows = [r for r in pred(m, "spec", s, "AffectNet", "__7cl") if r["label"] != "contempt"]
            assert len(rows) == 13206
            full = {r["image"]: r["pred_single"] for r in pred(m, "spec", s, "AffectNet")}
            assert all(full[r["image"]] == r["pred_single"] for r in rows), m
            comb = acc(pred(m, "comb", s, "AffectNet")) if m != "MSSTNet" else R[(m, "comb", s, "AffectNet")]["accuracy"]
            a8, a7 = acc(rows), acc(rows, "pred_7")
            if m != "MSSTNet":
                garde = lambda L: [r for r in L if dup[("AffectNet", r["image"])]["exact_combine"] == "0"]
                sd.append(acc(garde(pred(m, "comb", s, "AffectNet"))) - acc(garde(rows), "pred_7"))
            v.append((100 * np.mean([r["pred_single"] == "contempt" for r in rows]), a8, a7, comb, comb - a8, comb - a7))
        a = np.mean(v, axis=0)
        P(f"| {nom(m)} | {a[0]:.2f} | {a[1]:.2f} | {a[2]:.2f} | {a[3]:.2f} | {a[4]:+.2f} | {a[5]:+.2f} | " + (f"{np.mean(sd):+.2f}" if sd else "sans objet") + " |")

texte = "\n".join(out) + "\n"
open(os.path.join(ICI, "analyses.md"), "w", encoding="utf-8").write(texte)
print(texte)
