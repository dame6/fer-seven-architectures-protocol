"""Assemble RAPPORT_RESULTATS.md a partir de analyse/rapport_modele.md et des tableaux
generes par analyse_resultats.py, puis convertit en .docx avec pandoc.

    /opt/anaconda3/envs/fer/bin/python analyse/analyse_resultats.py
    /opt/anaconda3/envs/fer/bin/python analyse/construire_rapport.py
"""
import csv
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = os.path.join(ROOT, "analyse", "sorties")


def table_md(nom):
    txt = open(os.path.join(S, nom), encoding="utf-8").read().splitlines()
    # on enleve le titre "### ..." et les notes de bas de tableau (gerees dans le texte)
    return "\n".join(l for l in txt if l.startswith("|"))


def table_principale(colonne):
    rows = list(csv.reader(open(os.path.join(S, "tableau_resultats.csv"), encoding="utf-8"), delimiter=";"))
    ent, corps = rows[0], rows[1:]
    idx = [i for i, e in enumerate(ent) if e.endswith(colonne)]
    jeux = [ent[i].split(" ")[0] for i in idx]
    out = ["| Modèle | Entraînement | " + " | ".join(jeux) + " |", "|---|---|" + "---|" * len(jeux)]
    for r in corps:
        out.append("| " + " | ".join([r[0], r[1]] + [r[i] for i in idx]) + " |")
    return "\n".join(out)


sub = {
    "TABLE_ACC": table_principale("acc. (%)"),
    "TABLE_F1": table_principale("F1 macro (%)"),
    "TABLE_RQ1": table_md("tableau_RQ1.md"),
    "TABLE_RANGS": table_md("tableau_RQ2_rangs.md"),
    "TABLE_WILCOXON": table_md("tableau_RQ2_wilcoxon.md"),
    "TABLE_RQ3": table_md("tableau_RQ3.md"),
    "TABLE_RQ4": table_md("tableau_RQ4.md"),
    "TABLE_F1CLASSE": table_md("tableau_f1_par_classe.md"),
    "TABLE_CONFUSIONS": table_md("tableau_confusions.md"),
    "TABLE_CONV": table_md("tableau_convergence.md"),
}
def virgules(tableau):
    """Virgule decimale dans les tableaux generes, comme dans le texte francais."""
    return re.sub(r"(?<=\d)\.(?=\d)", ",", tableau)


def construire(modele, sortie):
    txt = open(os.path.join(ROOT, "analyse", modele), encoding="utf-8").read()
    txt = re.sub(r"\{\{(\w+)\}\}", lambda m: virgules(sub[m.group(1)]), txt)
    md = os.path.join(ROOT, sortie + ".md")
    open(md, "w", encoding="utf-8").write(txt)
    subprocess.run(["pandoc", md, "-o", os.path.join(ROOT, sortie + ".docx"), "--resource-path", ROOT,
                    "--from", "markdown+pipe_tables"], check=True)
    print("ecrit :", md)


construire("rapport_modele.md", "RAPPORT_RESULTATS")
construire("synthese_modele.md", "SYNTHESE_ARTICLE")
subprocess.run(["pandoc", os.path.join(ROOT, "AXES_AMELIORATION_ARTICLE.md"), "-o",
                os.path.join(ROOT, "AXES_AMELIORATION_ARTICLE.docx"), "--from", "markdown+pipe_tables"], check=True)
print("ecrit : AXES_AMELIORATION_ARTICLE.docx")
