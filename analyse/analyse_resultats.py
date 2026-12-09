"""Analyse complete des resultats (protocole, sections V et RQ1 a RQ4).

    /opt/anaconda3/envs/fer/bin/python analyse/analyse_resultats.py

Lit results/*.json et ecrit dans analyse/sorties/ :
  - tableaux CSV et Markdown (resultats, RQ1 a RQ4, par classe, convergence) ;
  - statistiques (statistiques.json) ;
  - figures PNG (matrices de confusion, F1 par classe, barres, RQ4).
"""

import glob
import itertools
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analyse", "sorties")
os.makedirs(OUT, exist_ok=True)

MODELES = {  # nom dans results/ -> nom affiche
    "EmoNeXt": "EmoNeXt",
    "ResidualMaskingNetwork": "ResMaskingNet",
    "MSSTNet": "MSSTNet",
    "Shuffle": "ShuffViT-DFER",
    "LOGO-Former": "LOGO-Former",
    "ResEmoteNet": "ResEmoteNet",
    "FER-former": "FER-former",
}
DYNAMIQUES = {"LOGO-Former", "MSSTNet"}
JEUX = ["FER2013", "RAF-DB", "AffectNet"]
NORM_JEU = {"fer2013": "FER2013", "FER2013": "FER2013", "rafdb": "RAF-DB", "RafDB": "RAF-DB",
            "RAF-DB": "RAF-DB", "affectnet": "AffectNet", "AffectNet": "AffectNet"}
CLASSES7 = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
CLASSES8 = ["angry", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
NOMS_FR = {"angry": "colère", "contempt": "mépris", "disgust": "dégoût", "fear": "peur",
           "happy": "joie", "neutral": "neutre", "sad": "tristesse", "surprise": "surprise"}
SYNONYMES = {"anger": "angry", "happiness": "happy", "sadness": "sad",
             # dossiers numeriques de RAF-DB (mapping officiel)
             "1": "surprise", "2": "fear", "3": "disgust", "4": "happy", "5": "sad", "6": "angry", "7": "neutral"}
# Performances publiees sur nos jeux (articles d'origine), en accuracy %.
PUBLIE = {
    ("ResEmoteNet", "FER2013"): 79.79, ("ResEmoteNet", "RAF-DB"): 94.76, ("ResEmoteNet", "AffectNet"): 72.93,
    ("EmoNeXt", "FER2013"): 73.34,
    ("ResMaskingNet", "FER2013"): 74.14,
    ("FER-former", "RAF-DB"): 91.30,
}


def canon(nom):
    n = str(nom).strip().lower()
    return SYNONYMES.get(n, n)


def charger():
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "*.json"))):
        r = json.load(open(p, encoding="utf-8"))
        if r["model"] not in MODELES:
            continue
        e = r.get("extra") or {}
        cm = r.get("confusion_matrix")
        noms = [canon(c) for c in (r.get("class_names") or [])]
        cm_c = None
        if cm is not None and noms:
            ordre = CLASSES8 if len(noms) == 8 else CLASSES7
            idx = [noms.index(c) for c in ordre]  # reordonne lignes/colonnes en ordre canonique
            cm_c = np.asarray(cm, dtype=float)[np.ix_(idx, idx)]
        rows.append({
            "modele": MODELES[r["model"]], "jeu": NORM_JEU[r["dataset"]], "graine": r["seed"],
            "type": "RQ4" if e.get("trained_on") == "combined" else "spec",
            "acc": r["accuracy"], "f1": r["f1_macro"], "cm": cm_c,
            "best_epoch": e.get("best_epoch"), "epochs": r.get("epochs"),
            "budget": e.get("epochs_budget"),
        })
    return rows


def ms(x):
    x = np.asarray(x, dtype=float)
    return (x.mean(), x.std(ddof=1) if len(x) > 1 else float("nan"), len(x))


def fmt(m, s, n=None):
    return f"{m:.2f} ± {s:.2f}" if not np.isnan(s) else f"{m:.2f}"


def acc7_depuis_cm8(cm):
    """Accuracy restreinte aux 7 classes de base (lignes 'contempt' ecartees ; une
    prediction 'contempt' sur une autre classe reste une erreur)."""
    keep = [i for i, c in enumerate(CLASSES8) if c != "contempt"]
    sub = cm[keep, :]
    diag = sum(cm[i, i] for i in keep)
    return 100.0 * diag / sub.sum()


def ecrire_md(nom, entetes, lignes, titre=None, notes=None):
    with open(os.path.join(OUT, nom), "w", encoding="utf-8") as f:
        if titre:
            f.write(f"### {titre}\n\n")
        f.write("| " + " | ".join(entetes) + " |\n|" + "---|" * len(entetes) + "\n")
        for l in lignes:
            f.write("| " + " | ".join(str(x) for x in l) + " |\n")
        if notes:
            f.write("\n" + notes + "\n")
    with open(os.path.join(OUT, nom.replace(".md", ".csv")), "w", encoding="utf-8") as f:
        f.write(";".join(entetes) + "\n")
        for l in lignes:
            f.write(";".join(str(x) for x in l) + "\n")


def main():
    rows = charger()
    S = {"n_resultats": len(rows)}
    modeles = [m for m in MODELES.values() if any(r["modele"] == m for r in rows)]
    get = defaultdict(list)
    for r in rows:
        get[(r["modele"], r["type"], r["jeu"])].append(r)

    # ---------------- Tableau principal ----------------
    lignes = []
    for m in modeles:
        for t in ["spec", "RQ4"]:
            l = [m, "par jeu" if t == "spec" else "combiné (RQ4)"]
            for j in JEUX:
                rs = get[(m, t, j)]
                if rs:
                    a, sa, n = ms([x["acc"] for x in rs]); f, sf, _ = ms([x["f1"] for x in rs])
                    l += [fmt(a, sa), fmt(f, sf), n]
                else:
                    l += ["-", "-", 0]
            lignes.append(l)
    ent = ["Modèle", "Entraînement"] + [f"{j} {k}" for j in JEUX for k in ("acc. (%)", "F1 macro (%)", "n")]
    ecrire_md("tableau_resultats.md", ent, lignes, "Accuracy et F1 macro sur les ensembles de test (moyenne ± écart-type sur les graines)",
              "AffectNet : 8 classes pour l'entraînement par jeu, 7 classes (sans « mépris ») pour l'entraînement combiné.")

    # ---------------- RQ1 : publie vs reproduit ----------------
    l1 = []
    S["RQ1"] = []
    for (m, j), pub in PUBLIE.items():
        rs = get[(m, "spec", j)]
        if not rs:
            continue
        x = np.array([r["acc"] for r in rs])
        moy, sd, n = ms(x)
        tcrit = stats.t.ppf(0.975, n - 1) if n > 1 else float("nan")
        ic = (moy - tcrit * sd / np.sqrt(n), moy + tcrit * sd / np.sqrt(n)) if n > 1 else (moy, moy)
        d = moy - pub
        l1.append([m, j, f"{pub:.2f}", fmt(moy, sd), f"{d:+.2f}", f"[{ic[0]-pub:+.2f} ; {ic[1]-pub:+.2f}]", n])
        S["RQ1"].append({"modele": m, "jeu": j, "publie": pub, "reproduit": moy, "sd": sd, "ecart": d,
                         "ic95_ecart": [ic[0] - pub, ic[1] - pub], "n": n})
    ecrire_md("tableau_RQ1.md", ["Modèle", "Jeu", "Publié (%)", "Reproduit (%)", "Écart (pts)", "IC 95 % de l'écart", "n"], l1,
              "RQ1 — Écart entre performances publiées et reproduites",
              "IC 95 % : intervalle de Student sur la moyenne des graines. AffectNet : la version utilisée n'est pas la "
              "distribution officielle ; la comparaison n'est qu'indicative.")

    # ---------------- RQ2 : stabilite du classement ----------------
    moyennes = {j: {m: ms([r["acc"] for r in get[(m, "spec", j)]])[0] for m in modeles if get[(m, "spec", j)]} for j in JEUX}
    rangs = {j: {m: rk for rk, m in enumerate(sorted(moyennes[j], key=lambda k: -moyennes[j][k]), 1)} for j in JEUX}
    l2 = [[m] + [f"{rangs[j][m]} ({moyennes[j][m]:.2f})" for j in JEUX] + [f"{np.mean([rangs[j][m] for j in JEUX]):.2f}"]
          for m in sorted(modeles, key=lambda k: np.mean([rangs[j][k] for j in JEUX]))]
    ecrire_md("tableau_RQ2_rangs.md", ["Modèle"] + [f"Rang {j} (acc.)" for j in JEUX] + ["Rang moyen"], l2,
              "RQ2 — Classement des architectures par jeu de données (entraînement par jeu)")
    S["RQ2"] = {"rangs": rangs, "spearman": {}}
    for a, b in itertools.combinations(JEUX, 2):
        ms_ = [m for m in modeles if m in rangs[a] and m in rangs[b]]
        rho, p = stats.spearmanr([moyennes[a][m] for m in ms_], [moyennes[b][m] for m in ms_])
        S["RQ2"]["spearman"][f"{a}~{b}"] = {"rho": rho, "p": p, "n": len(ms_)}
    # Friedman : blocs = (jeu, graine), traitements = modeles
    blocs = []
    for j in JEUX:
        graines = sorted({r["graine"] for r in rows if r["jeu"] == j and r["type"] == "spec"})
        for g in graines:
            ligne = []
            for m in modeles:
                v = [r["acc"] for r in get[(m, "spec", j)] if r["graine"] == g]
                ligne.append(v[0] if v else np.nan)
            if not np.isnan(ligne).any():
                blocs.append(ligne)
    blocs = np.array(blocs)
    if len(blocs) >= 2:
        chi2, pf = stats.friedmanchisquare(*blocs.T)
        k, nb = blocs.shape[1], blocs.shape[0]
        w = chi2 / (nb * (k - 1))  # W de Kendall
        S["RQ2"]["friedman"] = {"chi2": chi2, "p": pf, "blocs": nb, "k": k, "kendall_W": w}
    # Wilcoxon apparies modele vs modele (blocs jeu x graine), correction de Holm
    pairs = []
    for i, j in itertools.combinations(range(len(modeles)), 2):
        d = blocs[:, i] - blocs[:, j]
        try:
            p = stats.wilcoxon(blocs[:, i], blocs[:, j]).pvalue
        except ValueError:
            p = 1.0
        pt = stats.ttest_rel(blocs[:, i], blocs[:, j]).pvalue
        pairs.append([modeles[i], modeles[j], float(np.mean(d)), int(np.sum(d > 0)), p, pt])

    def holm(ps):
        ordre_, prev_, out = np.argsort(ps), 0.0, [0.0] * len(ps)
        for rnk, idx in enumerate(ordre_):
            prev_ = min(1.0, max(prev_, (len(ps) - rnk) * ps[idx])); out[idx] = prev_
        return out
    hw, ht = holm([x[4] for x in pairs]), holm([x[5] for x in pairs])
    for x, a1, a2 in zip(pairs, hw, ht):
        x += [a1, a2]
    nb_ = len(blocs)
    ecrire_md("tableau_RQ2_wilcoxon.md", ["Modèle A", "Modèle B", "Écart moyen A−B (pts)", f"Blocs où A > B (/{nb_})",
                                         "p Wilcoxon", "p Wilcoxon (Holm)", "p t apparié", "p t apparié (Holm)"],
              [[a, b, f"{d:+.2f}", w_, f"{p:.4f}", f"{q:.4f}", f"{pt:.2g}", f"{qt:.2g}"]
               for a, b, d, w_, p, pt, q, qt in sorted(pairs, key=lambda x: x[5])],
              "Comparaisons appariées entre architectures (blocs : jeu × graine, entraînement par jeu)",
              f"Avec {nb_} blocs, la plus petite valeur p exacte du Wilcoxon bilatéral est 2/2^{nb_} ; après correction de "
              "Holm sur 21 comparaisons, aucune paire ne peut atteindre 0,05. Le t apparié (sensibilité) est donc rapporté aussi.")
    S["RQ2"]["comparaisons_appariees"] = [{"A": a, "B": b, "ecart": d, "victoires_A": w_, "p_wilcoxon": p, "p_t": pt,
                                            "p_wilcoxon_holm": q, "p_t_holm": qt} for a, b, d, w_, p, pt, q, qt in pairs]

    # ---------------- RQ3 : dynamique vs statique ----------------
    l3 = []
    S["RQ3"] = {}
    for j in JEUX:
        dyn = [r["acc"] for m in modeles if m in DYNAMIQUES for r in get[(m, "spec", j)]]
        sta = [r["acc"] for m in modeles if m not in DYNAMIQUES for r in get[(m, "spec", j)]]
        u = stats.mannwhitneyu(dyn, sta, alternative="two-sided")
        best_static = max(moyennes[j][m] for m in modeles if m not in DYNAMIQUES)
        best_dyn = max(moyennes[j][m] for m in modeles if m in DYNAMIQUES)
        l3.append([j, fmt(*ms(dyn)[:2]), fmt(*ms(sta)[:2]), f"{np.mean(dyn) - np.mean(sta):+.2f}",
                   f"{best_dyn - best_static:+.2f}", f"{u.pvalue:.4f}"])
        S["RQ3"][j] = {"dyn": np.mean(dyn), "stat": np.mean(sta), "p_mannwhitney": u.pvalue,
                       "ecart_meilleurs": best_dyn - best_static}
    ecrire_md("tableau_RQ3.md", ["Jeu", "Dynamiques (LOGO-Former, MSSTNet)", "Statiques (5 modèles)", "Écart des moyennes",
                                 "Meilleur dynamique − meilleur statique", "p (Mann-Whitney)"], l3,
              "RQ3 — Architectures dynamiques (pseudo-clips) face aux architectures statiques")

    # ---------------- RQ4 : combine vs specifique ----------------
    l4, diffs_global, diffs_fr = [], [], []
    S["RQ4"] = {"par_modele": {}}
    for m in modeles:
        dm = []
        l = [m]
        for j in JEUX:
            spec = {r["graine"]: r for r in get[(m, "spec", j)]}
            comb = {r["graine"]: r for r in get[(m, "RQ4", j)]}
            gs = sorted(set(spec) & set(comb))
            if not gs:
                l.append("-"); continue
            if j == "AffectNet":
                a_spec = [acc7_depuis_cm8(spec[g]["cm"]) for g in gs if spec[g]["cm"] is not None]
                if len(a_spec) != len(gs):
                    l.append("-"); continue
            else:
                a_spec = [spec[g]["acc"] for g in gs]
            a_comb = [comb[g]["acc"] for g in gs]
            d = np.array(a_comb) - np.array(a_spec)
            dm += list(d); diffs_global += list(d)
            if j != "AffectNet":
                diffs_fr += list(d)
            l.append(f"{d.mean():+.2f}")
        p = stats.wilcoxon(dm).pvalue if len(dm) >= 2 and np.any(np.array(dm) != 0) else float("nan")
        l += [f"{np.mean(dm):+.2f}", f"{p:.4f}", len(dm)]
        l4.append(l)
        S["RQ4"]["par_modele"][m] = {"ecart_moyen": float(np.mean(dm)), "p": p, "n": len(dm)}
    S["RQ4"]["global"] = {"ecart_moyen": float(np.mean(diffs_global)), "p": stats.wilcoxon(diffs_global).pvalue,
                          "n": len(diffs_global), "n_ameliorations": int(np.sum(np.array(diffs_global) > 0))}
    S["RQ4"]["global_fer_raf"] = {"ecart_moyen": float(np.mean(diffs_fr)), "p": stats.wilcoxon(diffs_fr).pvalue,
                                  "n": len(diffs_fr)}
    ecrire_md("tableau_RQ4.md", ["Modèle", "Δ FER2013", "Δ RAF-DB", "Δ AffectNet (7 cl.)", "Δ moyen", "p (Wilcoxon)", "n"], l4,
              "RQ4 — Gain d'accuracy de l'entraînement combiné par rapport à l'entraînement par jeu (points)",
              "AffectNet : accuracy de l'entraînement par jeu recalculée sur les 7 classes de base à partir des matrices "
              "de confusion (images « mépris » écartées ; une prédiction « mépris » reste une erreur).")

    # ---------------- Par classe (rappel) et matrices de confusion ----------------
    lc = []
    for j in JEUX:
        classes = CLASSES8 if j == "AffectNet" else CLASSES7
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        for ax in axes.flat:
            ax.axis("off")
        for k, m in enumerate(modeles):
            cms = [r["cm"] for r in get[(m, "spec", j)] if r["cm"] is not None]
            if not cms:
                continue
            cm = np.sum(cms, axis=0)
            norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            rappel = np.diag(norm) * 100
            prec = np.diag(cm) / np.maximum(cm.sum(0), 1) * 100
            f1c = 2 * rappel * prec / np.maximum(rappel + prec, 1e-9)
            lc.append([m, j] + [f"{x:.1f}" for x in f1c] + (["-"] if len(classes) == 7 else []))
            ax = axes.flat[k]; ax.axis("on")
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
            ax.set_xticklabels([NOMS_FR[c] for c in classes], rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels([NOMS_FR[c] for c in classes], fontsize=8)
            for a in range(len(classes)):
                for b in range(len(classes)):
                    ax.text(b, a, f"{norm[a, b]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if norm[a, b] > 0.5 else "black")
            ax.set_title(f"{m} (n={len(cms)} graines)", fontsize=10)
        fig.suptitle(f"Matrices de confusion normalisées (rappel) — {j}, entraînement par jeu, cumul des graines", fontsize=13)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"confusion_{j}.png"), dpi=130)
        plt.close(fig)
    ecrire_md("tableau_f1_par_classe.md", ["Modèle", "Jeu"] + [NOMS_FR[c] for c in CLASSES8 if c != "contempt"] + ["mépris"],
              [l[:2] + (l[2:9] if len(l) == 10 and l[-1] == "-" else [l[2]] + l[4:10]) + ([l[3]] if len(l) == 10 and l[-1] != "-" else ["-"])
               for l in lc],
              "F1 par classe (%) — entraînement par jeu, matrices cumulées sur les graines")

    # ---------------- Convergence (epoque retenue = derniere ?) ----------------
    lconv = []
    for m in modeles:
        tot = derniere = 0
        for j in JEUX:
            for r in get[(m, "spec", j)]:
                if r["best_epoch"] and (r["budget"] or r["epochs"]):
                    tot += 1
                    derniere += int(int(r["best_epoch"]) >= int(r["budget"] or r["epochs"]))
        lconv.append([m, tot, derniere, f"{100 * derniere / tot:.0f} %" if tot else "-"])
    ecrire_md("tableau_convergence.md", ["Modèle", "Entraînements avec époque retenue connue", "Époque retenue = dernière", "Part"],
              lconv, "Garde-fou de convergence : meilleure époque (validation) égale à la dernière du budget")

    # ---------------- Figures de synthese ----------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=False)
    for ax, j in zip(axes, JEUX):
        ordre_m = sorted(modeles, key=lambda k: -moyennes[j][k])
        for t, dx, lab in [("spec", -0.2, "par jeu"), ("RQ4", 0.2, "combiné (RQ4)")]:
            vals = [ms([r["acc"] for r in get[(m, t, j)]]) if get[(m, t, j)] else (np.nan, np.nan, 0) for m in ordre_m]
            ax.bar(np.arange(len(ordre_m)) + dx, [v[0] for v in vals], 0.4, yerr=[v[1] for v in vals], capsize=3, label=lab)
        ax.set_xticks(range(len(ordre_m))); ax.set_xticklabels(ordre_m, rotation=40, ha="right")
        ax.set_title(j); ax.set_ylabel("accuracy test (%)")
        lo = np.nanmin([moyennes[j][m] for m in modeles]); ax.set_ylim(lo - 8, None); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "accuracy_par_modele.png"), dpi=130); plt.close(fig)

    # ---------------- Confusions dominantes (moyenne des modeles) ----------------
    lconf = []
    S["confusions"] = {}
    for j in JEUX:
        classes = CLASSES8 if j == "AffectNet" else CLASSES7
        norms = []
        for m in modeles:
            cms = [r["cm"] for r in get[(m, "spec", j)] if r["cm"] is not None]
            if cms:
                cm = np.sum(cms, axis=0)
                norms.append(cm / np.maximum(cm.sum(1, keepdims=True), 1))
        moy = np.mean(norms, axis=0)
        off = [(moy[a, b], a, b) for a in range(len(classes)) for b in range(len(classes)) if a != b]
        top = sorted(off, reverse=True)[:5]
        S["confusions"][j] = [{"vraie": classes[a], "predite": classes[b], "taux": v} for v, a, b in top]
        for v, a, b in top:
            lconf.append([j, NOMS_FR[classes[a]], NOMS_FR[classes[b]], f"{100 * v:.1f}"])
    ecrire_md("tableau_confusions.md", ["Jeu", "Classe vraie", "Classe prédite", "Taux moyen (%)"], lconf,
              "Les cinq confusions les plus fréquentes par jeu (moyenne des 7 modèles, entraînement par jeu)")

    # ---------------- RQ2 sur le F1 macro ----------------
    moyf = {j: {m: ms([r["f1"] for r in get[(m, "spec", j)]])[0] for m in modeles if get[(m, "spec", j)]} for j in JEUX}
    S["RQ2"]["spearman_f1"] = {}
    for a, b in itertools.combinations(JEUX, 2):
        rho, p = stats.spearmanr([moyf[a][m] for m in modeles], [moyf[b][m] for m in modeles])
        S["RQ2"]["spearman_f1"][f"{a}~{b}"] = {"rho": rho, "p": p}
    # concordance acc / F1 au sein de chaque jeu
    S["RQ2"]["spearman_acc_f1"] = {j: stats.spearmanr([moyennes[j][m] for m in modeles],
                                                      [moyf[j][m] for m in modeles])[0] for j in JEUX}

    # ---------------- Figure RQ4 ----------------
    fig, ax = plt.subplots(figsize=(10, 4.5))
    w = 0.26
    for k, j in enumerate(JEUX):
        vals = []
        for l in l4:
            v = l[1 + k]
            vals.append(float(v) if v != "-" else np.nan)
        ax.bar(np.arange(len(l4)) + (k - 1) * w, vals, w, label=j + (" (7 cl.)" if j == "AffectNet" else ""))
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(l4))); ax.set_xticklabels([l[0] for l in l4], rotation=30, ha="right")
    ax.set_ylabel("Δ accuracy combiné − par jeu (pts)"); ax.legend(); ax.set_title("RQ4 — Effet de l'entraînement combiné")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "RQ4_gains.png"), dpi=130); plt.close(fig)

    json.dump(S, open(os.path.join(OUT, "statistiques.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)
    print(f"{len(rows)} resultats analyses -> {OUT}")
    print(json.dumps({k: S[k] for k in ("RQ3", "RQ4")}, indent=1, default=float)[:1500])
    print("RQ2 Friedman:", S["RQ2"].get("friedman")); print("Spearman:", S["RQ2"]["spearman"])


if __name__ == "__main__":
    main()
