"""Controle des images FFHQ du test AffectNet (posterieur aux resultats, 5 decembre 2026 ; non repris
dans l'article a cette date).

Question : les images FFHQ etiquetees « surprise » ou « degout » sont-elles mal etiquetees, ou les
modeles entraines sur AffectNet se fient-ils a la source ? On les fait juger par les modeles entraines
sur FER2013 ou sur RAF-DB, qui n'ont jamais vu FFHQ, et on compare avec les autres images des memes
classes. Inference seule, graine 2003, un recadrage.

    & "python" -I -X utf8 "<ce fichier>"

Les predictions deja presentes dans predictions_transfert/ ne sont pas recalculees.
Sorties : predictions_transfert/*.tsv et controle_ffhq.md."""
import os, sys

import torch
from torch.utils.data import DataLoader

ICI = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(ICI))
SORTIE = os.path.join(ICI, "predictions_transfert")
sys.path.insert(0, ICI)
import eval as E  # noqa: E402
from verifier import canon, lire  # noqa: E402

M = ["EmoNeXt", "ResidualMaskingNetwork", "MSSTNet", "Shuffle", "LOGO-Former", "ResEmoteNet"]
NOM = {"ResidualMaskingNetwork": "ResMaskingNet", "Shuffle": "ShuffViT-DFER"}
nom = lambda m: NOM.get(m, m)
SOURCES = ["RafDB", "FER2013"]
JEU = {"RafDB": "RAF-DB", "FER2013": "FER2013"}
CLASSES = {"surprise": "surprise", "disgust": "dégoût"}


def fichier(m, source):
    return os.path.join(SORTIE, f"{m}__entraine-{source}__seed2003__AffectNet.tsv")


def inferer():
    os.makedirs(SORTIE, exist_ok=True)
    manquants = [(m, s) for m in M for s in SOURCES if not os.path.exists(fichier(m, s))]
    if not manquants:
        return
    torch.set_num_threads(16)
    items = [it for it in E.test_items(ROOT, "AffectNet", "spec") if it[2] in CLASSES]
    chemin = list(sys.path)
    for m, source in manquants:
        # chaque depot a son propre paquet « models » : on repart d'un chemin propre
        sys.path[:] = chemin
        for k in [k for k in sys.modules if k == "models" or k.startswith("models.") or k == "ResEmoteNet"]:
            del sys.modules[k]
        classes = E.train_classes(ROOT, source)
        torch.manual_seed(0)
        tf, run, _ = E.build(ROOT, m, source, len(classes), 2003, "spec", False)
        lignes = ["image\tlabel\tpred_single"]
        with torch.inference_mode():
            for x, idx in DataLoader(E.Images(items, tf), batch_size=32, num_workers=0):
                p = run(x)["pred_single"].argmax(1)
                lignes += [f"{items[i][1]}\t{items[i][2]}\t{classes[int(p[k])]}" for k, i in enumerate(idx.tolist())]
        with open(fichier(m, source) + ".tmp", "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lignes) + "\n")
        os.replace(fichier(m, source) + ".tmp", fichier(m, source))
        print("fait :", nom(m), JEU[source], flush=True)


def mesures(rows, classe, ffhq):
    g = [r for r in rows if canon(r["label"]) == classe and ("ffhq" in r["image"].lower()) == ffhq]
    juste = 100 * sum(canon(r["pred_single"]) == classe for r in g) / len(g)
    nj = 100 * sum(canon(r["pred_single"]) in ("neutral", "happy") for r in g) / len(g)
    return len(g), juste, nj


def tableau(P, titre, source):
    P(f"\n## {titre}\n")
    P("| Modèle | Classe | FFHQ : n | FFHQ : reconnue | Autres : n | Autres : reconnue | FFHQ : répondue neutre ou joie | Autres : répondue neutre ou joie |")
    P("|---|---|---|---|---|---|---|---|")
    for m in M:
        if source:
            rows = lire(fichier(m, source))
            assert len(rows) == 3168, (m, source, len(rows))
        else:
            rows = lire(os.path.join(ICI, "predictions", f"{m}__spec__seed2003__AffectNet.tsv"))
        for c, fr in CLASSES.items():
            n1, a1, b1 = mesures(rows, c, True)
            n0, a0, b0 = mesures(rows, c, False)
            P(f"| {nom(m)} | {fr} | {n1} | {a1:.1f} % | {n0} | {a0:.1f} % | {b1:.1f} % | {b0:.1f} % |")


def main():
    inferer()
    out = []
    P = out.append
    P("# Images FFHQ « surprise » et « dégoût » jugées par des modèles qui n'ont jamais vu FFHQ")
    P("\nContrôle postérieur aux résultats, inférence seule, graine 2003, un recadrage. Non repris dans l'article "
      "au 5 décembre 2026. Le « mépris » ne peut pas être testé : cette classe n'existe ni dans FER2013 ni dans RAF-DB.")
    tableau(P, "1. Modèles entraînés sur RAF-DB", "RafDB")
    tableau(P, "2. Modèles entraînés sur FER2013", "FER2013")
    tableau(P, "3. Pour comparaison : modèles entraînés sur AffectNet", None)
    P("\n## Lecture\n")
    P("- RAF-DB : les six modèles reconnaissent la surprise plus souvent sur les images FFHQ que sur les autres, et les "
      "prennent moins souvent pour neutre ou joie. Cela ne va pas dans le sens d'étiquettes « surprise » erronées et "
      "appuie l'explication par la source chez les modèles entraînés sur AffectNet.")
    P("- FER2013 : les résultats sont faibles sur les deux groupes et de sens variable selon le modèle ; ils ne permettent pas de conclure.")
    P("- Dégoût : seulement 47 images FFHQ ; à lire avec prudence.")
    P("- Limites : une seule graine ; aucune réannotation des images ; les images FFHQ peuvent différer des autres par "
      "leur qualité, ce qui peut les rendre plus faciles à reconnaître.")
    with open(os.path.join(ICI, "controle_ffhq.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
