"""Export six real test cases (image, ground truth, prediction, uncertainty) for the portfolio panel.

Automatic selection rule, no manual choice: in each test set, sort the images by the published
per-image Dice and take the ranks closest to the 5th, 50th and 95th percentiles.

Usage: python src/export_cases.py --out demo/cases
"""
import argparse
import io
import json
import pathlib

import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="demo/cases")
a = ap.parse_args()
OUT = ROOT / a.out
OUT.mkdir(parents=True, exist_ok=True)

parts = sorted((ROOT / "results").glob("unet_resnet18_fp16.pt.part*"), key=lambda f: int(f.suffix[5:]))
state = torch.load(io.BytesIO(b"".join(f.read_bytes() for f in parts)), map_location="cpu")
model = smp.Unet("resnet18", encoder_weights=None, classes=1)
model.load_state_dict({k: v.float() for k, v in state.items()})
model.eval()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def predict(X):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 16):
            x = (torch.tensor(X[i:i + 16]).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD
            f = lambda z: torch.sigmoid(model(z))
            p = (f(x) + f(x.flip(3)).flip(3) + f(x.flip(2)).flip(2) + f(x.flip(2).flip(3)).flip(3).flip(2)) / 4
            out.append(p[:, 0].numpy())
    return np.concatenate(out)


def dice(p, g):
    s = p.sum() + g.sum()
    return 1.0 if s == 0 else 2 * (p & g).sum() / s


K, C = np.load(ROOT / "data/cache/kvasir_192.npz"), np.load(ROOT / "data/cache/cvc_192.npz")
cases = []
for name, X, Y in (("kvasir_test", K["Xte"], K["Yte"]), ("cvc_clinicdb", C["X"], C["Y"])):
    z = np.load(ROOT / f"results/per_image_{name}.npz")
    P = predict(X) > 0.5
    G = Y.astype(bool)
    d = np.array([dice(p, g) for p, g in zip(P, G)])
    gap = np.abs(d - z["dice"])
    print(name, "n", len(d), "mean Dice recomputed", round(d.mean(), 4), "published", round(z["dice"].mean(), 4),
          "largest per-image gap", round(gap.max(), 4), "images with gap > 0.01:", int((gap > 0.01).sum()))
    order = np.argsort(z["dice"], kind="stable")
    med = float(np.median(z["uncertainty"]))
    for q in (5, 50, 95):
        i = int(order[round(q / 100 * (len(d) - 1))])
        stem = f"{name}_p{q:02d}"
        shown = X[i].copy()
        if name == "kvasir_test":  # hide the on-screen exam date and time, after prediction
            shown[30:97, 0:49 if q == 5 else 37] = 0
        Image.fromarray(shown).save(OUT / f"{stem}.webp", quality=88, method=6)
        for kind, m in (("truth", G[i]), ("pred", P[i])):
            Image.fromarray(m.astype(np.uint8) * 255).convert("1").save(OUT / f"{stem}_{kind}.png")
        cases.append({"set": name, "percentile": q, "index": i, "dice": round(float(z["dice"][i]), 4),
                      "dice_recomputed": round(float(d[i]), 4), "uncertainty": round(float(z["uncertainty"][i]), 6),
                      "flagged_10pct": bool(z["uncertainty"][i] >= np.sort(z["uncertainty"])[-int(round(0.1 * len(d)))]),
                      "uncertainty_median": round(med, 6), "polyp_share": round(float(G[i].mean()), 4),
                      "pred_share": round(float(P[i].mean()), 4), "file": stem})
json.dump(cases, open(OUT / "cases.json", "w"), indent=1)
for c in cases:
    print(c)
