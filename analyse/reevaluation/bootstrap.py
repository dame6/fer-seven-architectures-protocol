"""Incertitude due au tirage des images de test (analyse posterieure aux resultats, 5 decembre 2026).

Reechantillonnage avec remise des images de test (bootstrap apparie : les memes images pour tous les
modeles), 100 000 tirages, a partir des predictions image par image de la reevaluation. Les modeles ne
sont pas reentraines : seule la composition du test varie.

1) RQ2, six modeles, graine 2003, un seul recadrage : intervalle a 95 % de l'accuracy, stabilite du
   classement et du W de Kendall (les trois jeux sont reechantillonnes independamment).
2) RQ4, FER2013 et RAF-DB : intervalle a 95 % du gain « combine moins par jeu » (EmoNeXt : moyenne des
   trois graines ; autres modeles : graine 2003).

Comme seul le nombre d'images par motif de reponses compte, reechantillonner les images revient a un
tirage multinomial sur les motifs distincts. Sortie : bootstrap.md."""
import collections, os, sys

import numpy as np
from scipy.stats import rankdata

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
from verifier import canon, lire  # noqa: E402

DS = ["FER2013", "RafDB", "AffectNet"]
JEU = {"FER2013": "FER2013", "RafDB": "RAF-DB", "AffectNet": "AffectNet"}
MODELS = ["EmoNeXt", "ResidualMaskingNetwork", "MSSTNet", "Shuffle", "LOGO-Former", "ResEmoteNet"]
NOM = {"ResidualMaskingNetwork": "ResMaskingNet", "Shuffle": "ShuffViT-DFER"}
nom = lambda m: NOM.get(m, m)
B = 100_000
RNG = np.random.default_rng(2026)
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))


def juste(m, v, s, d):
    """image -> 1 si la prediction a un recadrage est juste, 0 sinon."""
    f = os.path.join(ICI, "predictions", f"{m}__{v}__seed{s}__{d}.tsv")
    return {r["image"]: int(canon(r["pred_single"]) == canon(r["label"])) for r in lire(f)}


def retirer(valeurs):
    """valeurs : tableau (images, colonnes). Renvoie les B moyennes reechantillonnees (B, colonnes), en %."""
    motifs, effectifs = np.unique(valeurs, axis=0, return_counts=True)
    n = len(valeurs)
    tirages = RNG.multinomial(n, effectifs / n, size=B)
    return 100 * (tirages @ motifs) / n


def ic(x):
    return np.percentile(x, [2.5, 97.5])


def kendall_w(rangs):
    """rangs : (B, jeux, modeles), sans ex aequo apres rankdata moyen (correction negligee)."""
    k, n = rangs.shape[1], rangs.shape[2]
    sommes = rangs.sum(axis=1)
    s = ((sommes - sommes.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    return 12 * s / (k ** 2 * (n ** 3 - n))


P("# Incertitude de test par bootstrap apparié (analyse postérieure aux résultats)\n")
P(f"{B} tirages, générateur numpy initialisé à 2026. Six modèles, graine 2003, un seul recadrage.\n")
P("## 1. Accuracy et intervalle à 95 % (test complet)\n")
P("| Jeu | n | Modèle | Accuracy | IC 95 % | Demi-largeur |")
P("|---|---|---|---|---|---|")
ACC, OBS, demi = {}, {}, collections.defaultdict(list)
for d in DS:
    L = [juste(m, "spec", 2003, d) for m in MODELS]
    images = sorted(L[0])
    assert all(sorted(x) == images for x in L)
    V = np.array([[x[i] for x in L] for i in images])
    ACC[d], OBS[d] = retirer(V), 100 * V.mean(axis=0)
    for j, m in enumerate(MODELS):
        bas, haut = ic(ACC[d][:, j])
        demi[d].append((haut - bas) / 2)
        P(f"| {JEU[d]} | {len(images)} | {nom(m)} | {OBS[d][j]:.2f} | [{bas:.2f} ; {haut:.2f}] | {(haut - bas) / 2:.2f} |")
P("")
for d in DS:
    P(f"- {JEU[d]} : demi-largeur de {min(demi[d]):.2f} à {max(demi[d]):.2f} point")

# PrivateTest seul (comparaisons publiees de FER2013)
L = [juste(m, "spec", 2003, "FER2013") for m in MODELS]
images = sorted(i for i in L[0] if "PrivateTest" in i)
V = np.array([[x[i] for x in L] for i in images])
A = retirer(V)
P(f"\nPrivateTest seul ({len(images)} images) :")
for j, m in enumerate(MODELS):
    bas, haut = ic(A[:, j])
    P(f"- {nom(m)} : {100 * V[:, j].mean():.2f} [{bas:.2f} ; {haut:.2f}], demi-largeur {(haut - bas) / 2:.2f}")

P("\n## 2. Stabilité du classement quand les images de test sont retirées au sort\n")
R = np.stack([rankdata(-ACC[d], axis=1) for d in DS], axis=1)  # (B, jeux, modeles) ; 1 = meilleur
ro = np.stack([rankdata(-OBS[d]) for d in DS])
w = kendall_w(R)
P(f"W de Kendall (six modèles, graine 2003) observé : {kendall_w(ro[None])[0]:.3f} ; "
  f"intervalle à 95 % [{ic(w)[0]:.3f} ; {ic(w)[1]:.3f}] ; minimum {w.min():.3f}\n")
i = {m: j for j, m in enumerate(MODELS)}
deux = [i["EmoNeXt"], i["ResidualMaskingNetwork"]]
milieu = [i["MSSTNet"], i["Shuffle"], i["LOGO-Former"]]
dernier = i["ResEmoteNet"]
P("| Jeu | EmoNeXt et ResMaskingNet aux deux premières places | ResEmoteNet dernier (sur six) | Trois modèles médians aux places 3 à 5 | EmoNeXt devant ResMaskingNet | Ordre complet identique à l'ordre observé |")
P("|---|---|---|---|---|---|")
tout = np.ones(B, bool)
for k, d in enumerate(DS):
    top = (R[:, k, deux] <= 2).all(axis=1)
    fin = R[:, k, dernier] == 6
    mil = ((R[:, k, milieu] >= 3) & (R[:, k, milieu] <= 5)).all(axis=1)
    tout &= top & fin & mil
    premier = ACC[d][:, deux[0]] > ACC[d][:, deux[1]]
    meme = (R[:, k, :] == ro[k]).all(axis=1)
    P(f"| {JEU[d]} | {100 * top.mean():.2f} % | {100 * fin.mean():.2f} % | {100 * mil.mean():.2f} % | "
      f"{100 * premier.mean():.1f} % | {100 * meme.mean():.1f} % |")
P(f"\nStructure en trois groupes (2 en tête, 3 au milieu, ResEmoteNet dernier) conservée sur les trois jeux "
  f"à la fois : {100 * tout.mean():.2f} % des tirages.")

P("\n## 3. RQ4 : gain du modèle combiné, intervalle à 95 % (FER2013 et RAF-DB)\n")
P("| Modèle | Règle de sélection | Jeu | Graines | Gain (pts) | IC 95 % |")
P("|---|---|---|---|---|---|")
MEME = ["EmoNeXt", "ResidualMaskingNetwork", "ResEmoteNet"]
AUTRES = ["Shuffle", "LOGO-Former"]
G = {}
for d in ["FER2013", "RafDB"]:
    for m in MEME + AUTRES:
        graines = [2001, 2002, 2003] if m == "EmoNeXt" else [2003]
        diffs = []
        for s in graines:
            a, b = juste(m, "spec", s, d), juste(m, "comb", s, d)
            images = sorted(a)
            assert sorted(b) == images
            diffs.append(np.array([b[x] - a[x] for x in images]))
        G[(m, d)] = np.mean(diffs, axis=0)
        t = retirer(G[(m, d)][:, None])[:, 0]
        P(f"| {nom(m)} | {'même' if m in MEME else 'validation incluse'} | {JEU[d]} | {len(graines)} | "
          f"{100 * G[(m, d)].mean():+.2f} | [{ic(t)[0]:+.2f} ; {ic(t)[1]:+.2f}] |")
P("")
for titre, groupe in (("Trois modèles à règle égale", MEME), ("Deux modèles avec images de validation", AUTRES)):
    total = []
    for d in ["FER2013", "RafDB"]:
        v = np.mean([G[(m, d)] for m in groupe], axis=0)
        t = retirer(v[:, None])[:, 0]
        total.append(t)
        P(f"- {titre}, {JEU[d]} : gain moyen {100 * v.mean():+.2f} [{ic(t)[0]:+.2f} ; {ic(t)[1]:+.2f}]")
    t = (total[0] + total[1]) / 2
    obs = np.mean([100 * np.mean([G[(m, d)] for m in groupe], axis=0).mean() for d in ["FER2013", "RafDB"]])
    P(f"- {titre}, moyenne des deux jeux : {obs:+.2f} [{ic(t)[0]:+.2f} ; {ic(t)[1]:+.2f}]")

open(os.path.join(ICI, "bootstrap.md"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("\n".join(out))
