"""Reevaluation par inference seule (aucun entrainement) a partir des poids sauvegardes.

    python -I eval.py <racine_projet> <dossier_sortie> --model M --variant spec|comb --seed S
                      --datasets FER2013,RafDB,AffectNet [--tencrop FER2013] [--limit N]

Ecrit une ligne par image de test (chemin, vraie classe, prediction). Reprend la ou il s'est
arrete en cas de coupure. Les transformations de test sont recopiees des notebooks.
"""
import argparse, os, sys, time

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

CANON = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
RAF = {"1": "surprise", "2": "fear", "3": "disgust", "4": "happy", "5": "sad", "6": "angry", "7": "neutral"}
SYN = {"anger": "angry", "happiness": "happy", "sadness": "sad"}
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".pgm"}
SPLITS = {"FER2013": ("FER2013/train", "FER2013/test"),
          "RafDB": ("RafDB/DATASET/train", "RafDB/DATASET/test"),
          "AffectNet": ("affectnet/archive (3)/Train", "affectnet/archive (3)/Test")}
EMONEXT = {
    2001: {"FER2013": "FER2013_2026-10-20_19-52-47", "RafDB": "RafDB_2026-10-21_03-37-57",
           "AffectNet": "AffectNet_2026-10-21_06-58-01", "comb": "combined_2026-10-21_11-55-07"},
    2002: {"FER2013": "FER2013_2026-10-25_19-09-40", "RafDB": "RafDB_2026-10-26_02-54-49",
           "AffectNet": "AffectNet_2026-10-26_06-13-52", "comb": "combined_2026-10-26_20-44-11"},
    2003: {"FER2013": "FER2013_2026-11-01_05-58-41", "RafDB": "RafDB_2026-11-01_13-43-49",
           "AffectNet": "AffectNet_2026-11-02_22-07-51", "comb": "combined_2026-11-03_03-04-57"},
}


def class_name(dataset, folder):
    f = folder.lower()
    return RAF[f] if dataset == "RafDB" else SYN.get(f, f)


def train_classes(root, dataset):
    d = os.path.join(root, "dataset", SPLITS[dataset][0])
    names = sorted({e.name.lower() for e in os.scandir(d) if e.is_dir()})
    return [class_name(dataset, n) for n in names]


def test_items(root, dataset, variant):
    d = os.path.join(root, "dataset", SPLITS[dataset][1])
    items = []
    for folder in sorted((e.name for e in os.scandir(d) if e.is_dir()), key=str.lower):
        lab = class_name(dataset, folder)
        if variant == "comb" and lab not in CANON:
            continue
        for f in sorted(os.listdir(os.path.join(d, folder))):
            if os.path.splitext(f)[1].lower() in EXT:
                items.append((os.path.join(d, folder, f), f"{folder}/{f}", lab))
    return items


class Images(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.tf(Image.open(self.items[i][0]).convert("RGB")), i


def rep3(x):
    return x.repeat(3, 1, 1)


def stack_crops(crops):
    return torch.stack([rep3(T.functional.to_tensor(c)) for c in crops])


def resize_norm(size, mean, std, gray=False):
    steps = [T.Resize((size, size))]
    if gray:
        steps.append(T.Grayscale(num_output_channels=3))
    return T.Compose(steps + [T.ToTensor(), T.Normalize(mean, std)])


def build(root, model, weights_key, n, seed, variant, tencrop):
    """Renvoie (transform, fonction lot -> logits ou predictions, chemin des poids)."""
    p = lambda *a: os.path.join(root, *a)
    comb = variant == "comb"
    if model == "EmoNeXt":
        sys.path.insert(0, p("EmoNeXt-FER-Refined"))
        from ema_pytorch import EMA
        from models import get_model
        w = p("EmoNeXt-FER-Refined", "out", f"EmoNeXt_tiny_{EMONEXT[seed]['comb' if comb else weights_key]}.pt")
        data = torch.load(w, map_location="cpu", weights_only=True)
        net = get_model(n, "tiny", in_22k=False)
        ema = EMA(net)
        ema.load_state_dict(data["ema"])
        ema.eval()
        if tencrop:
            tf = T.Compose([T.Grayscale(), T.Resize(236), T.TenCrop(224), T.Lambda(stack_crops)])

            def run(x):
                b, k = x.shape[:2]
                logits = ema(x.flatten(0, 1))[1].view(b, k, -1)
                # le recadrage central est le 5e de TenCrop
                return {"pred_single": logits[:, 4], "pred_ten": logits.mean(1)}
        else:
            tf = T.Compose([T.Grayscale(), T.Resize(236), T.CenterCrop(224), T.ToTensor(), T.Lambda(rep3)])

            def run(x):
                return {"pred_single": ema(x)[1]}
        return tf, run, w

    if model == "ResidualMaskingNetwork":
        sys.path.insert(0, p("ResidualMaskingNetwork"))
        from models.resmasking import resmasking_dropout1
        low = {"FER2013": "fer2013", "RafDB": "rafdb", "AffectNet": "affectnet"}
        w = p("ResidualMaskingNetwork", "checkpoints_notebook",
              f"resmasking_dropout1_{'combined' if comb else low[weights_key]}_best.pt")
        net = resmasking_dropout1(in_channels=3, num_classes=n, weight_path="")
        net.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(512, n))
        data = torch.load(w, map_location="cpu", weights_only=True)
        net.load_state_dict(data["model_state_dict"])
        tf = T.Compose([T.Grayscale(num_output_channels=3), T.Resize((224, 224)), T.ToTensor()])
        net.eval()
        return tf, lambda x: {"pred_single": net(x)}, w

    if model == "ResEmoteNet":
        sys.path.insert(0, p("ResEmoteNet", "approach"))
        from ResEmoteNet import ResEmoteNet
        w = p("ResEmoteNet", "checkpoints_train_test",
              "best_model_combined.pt" if comb else f"best_model_{weights_key}.pth")
        net = ResEmoteNet()
        net.fc4 = nn.Linear(net.fc4.in_features, n)
        data = torch.load(w, map_location="cpu", weights_only=True)
        net.load_state_dict(data.get("model_state_dict", data.get("model", data)))
        tf = T.Compose([T.Resize((64, 64)), T.Grayscale(num_output_channels=3), T.ToTensor(), T.Normalize(*IMAGENET)])
        net.eval()
        return tf, lambda x: {"pred_single": net(x)}, w

    if model == "LOGO-Former":
        sys.path.insert(0, p("LOGO-Former"))
        from models import get_model
        low = {"FER2013": "fer2013", "RafDB": "raf-db", "AffectNet": "affectnet"}
        w = p("LOGO-Former", f"logoformer_{'combined' if comb else low[weights_key]}.pt")
        net = get_model(num_classes=n, num_frames=8, img_size=112, embed_dim=512, depth=4, num_heads=8,
                        temporal_window=4, spatial_window=2, mlp_ratio=4.0, pool_mode="avg", lambda_reg=1.0,
                        pretrained_backbone=False)
        net.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
        tf = resize_norm(112, *IMAGENET)
        net.eval()
        return tf, lambda x: {"pred_single": net(x.unsqueeze(1).expand(-1, 8, -1, -1, -1).contiguous())[1]}, w

    if model == "MSSTNet":
        sys.path.insert(0, p("MSSTNET"))
        from models import get_model
        w = p("MSSTNET", f"msstnet_best_{weights_key}.pt")
        net = get_model(num_classes=n, num_frames=8, img_size=112, embed_dim=768, num_patches=16, num_heads=8,
                        tformer_depths=(2, 2, 2), pretrained_backbone=False)
        net.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
        tf = resize_norm(112, *IMAGENET)
        net.eval()
        return tf, lambda x: {"pred_single": net(x.unsqueeze(1).repeat(1, 8, 1, 1, 1))[1]}, w

    if model == "Shuffle":
        sys.path.insert(0, p("Shuffle"))
        from models import get_model
        low = {"FER2013": "fer2013", "RafDB": "rafdb", "AffectNet": "affectnet"}
        w = p("Shuffle", "out", f"shuffvit_{'combined' if comb else low[weights_key]}.pt")
        net = get_model(num_classes=n, pretrained=False, shufflenet_width="1.0x", efficientvit_variant="m2",
                        img_size=224, classifier_hidden=(512, 256), dropout=0.3, use_timm_efficientvit=False)
        data = torch.load(w, map_location="cpu", weights_only=True)
        net.load_state_dict(data["model"])
        tf = resize_norm(224, *IMAGENET)
        net.eval()
        return tf, lambda x: {"pred_single": net(x)}, w
    raise SystemExit("modele inconnu : " + model)


def read_done(path, ncol):
    """Relit les lignes completes d'une sortie existante et supprime une ligne tronquee."""
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8", newline="") as f:
        lines = f.read().split("\n")
    good = [l for l in lines[1:-1] if len(l.split("\t")) == ncol]
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join([lines[0]] + good) + "\n")
    return {l.split("\t")[0] for l in good}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("out")
    ap.add_argument("--model", required=True); ap.add_argument("--variant", choices=["spec", "comb"], required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--datasets", required=True)
    ap.add_argument("--tencrop", default=""); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--sept", action="store_true", help="ajoute pred_7 : meilleur score hors mepris")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    loaded = {}
    for ds in a.datasets.split(","):
        classes = CANON if a.variant == "comb" else train_classes(a.root, ds)
        ten = ds in a.tencrop.split(",")
        sept = a.sept and a.variant == "spec" and "contempt" in classes
        cols = ["image", "label"] + (["pred_single", "pred_ten"] if ten else ["pred_single"]) + (["pred_7"] if sept else [])
        name = f"{a.model}__{a.variant}__seed{a.seed}__{ds}{'__ten' if ten else ''}{'__7cl' if sept else ''}.tsv"
        out = os.path.join(a.out, name)
        done = read_done(out, len(cols))
        items = test_items(a.root, ds, a.variant)
        total = len(items)
        if a.limit:
            items = items[:: max(1, total // a.limit)][: a.limit]
        items = [it for it in items if it[1] not in done]
        if not items:
            print(f"{name}: deja complet ({total} images)", flush=True)
            continue
        key = (ds if a.variant == "spec" else "comb", ten)
        if key not in loaded:
            loaded.clear()
            torch.manual_seed(0)
            loaded[key] = build(a.root, a.model, ds, len(classes), a.seed, a.variant, ten)
        tf, run, w = loaded[key]
        bs = max(1, a.batch // 8) if ten else a.batch
        loader = DataLoader(Images(items, tf), batch_size=bs, shuffle=False, num_workers=a.workers)
        print(f"{name}: {len(items)} images a traiter (sur {total}), poids {os.path.basename(w)}", flush=True)
        new = not os.path.exists(out)
        t0 = time.time(); t1 = None; n = n1 = 0; ok = {c: 0 for c in cols[2:]}; last = 0
        with open(out, "a", encoding="utf-8", newline="") as f, torch.inference_mode():
            if new:
                f.write("\t".join(cols) + "\n")
            for x, idx in loader:
                scores = run(x)
                if sept:
                    scores["pred_7"] = scores["pred_single"].clone()
                    scores["pred_7"][:, classes.index("contempt")] = float("-inf")
                preds = {c: v.argmax(1) for c, v in scores.items()}
                for k, i in enumerate(idx.tolist()):
                    _, rel, lab = items[i]
                    row = [rel, lab]
                    for c in cols[2:]:
                        pred = classes[int(preds[c][k])]
                        ok[c] += pred == lab
                        row.append(pred)
                    f.write("\t".join(row) + "\n")
                f.flush()
                n += len(idx)
                if t1 is None:
                    t1, n1 = time.time(), n
                if time.time() - last > 60:
                    last = time.time()
                    print(f"  {n}/{len(items)}  " + "  ".join(f"{c} {100 * v / n:.2f}%" for c, v in ok.items()), flush=True)
        rate = (n - n1) / max(time.time() - t1, 1e-9) if n > n1 else n / (time.time() - t0)
        print(f"{name}: fini en {time.time() - t0:.0f} s, {rate:.1f} images/s en regime etabli ; "
              + "  ".join(f"{c} {100 * v / n:.2f}%" for c, v in ok.items()), flush=True)


if __name__ == "__main__":
    main()
