"""Characterise complete misses (Dice < 0.05) on each test set: how many have
an empty prediction, how small the polyps are, and whether the TTA uncertainty
would have flagged them. Writes results/failure_analysis.json."""
import json
import pathlib

import numpy as np
import segmentation_models_pytorch as smp
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = ROOT / "results"
parts = sorted(R.glob("unet_resnet18_fp16.pt.part*"), key=lambda f: int(f.suffix[5:]))
src = parts if parts else [R / "unet_resnet18_fp16.pt"]
import io
state = torch.load(io.BytesIO(b"".join(f.read_bytes() for f in src)), map_location="cpu")
m = smp.Unet("resnet18", encoder_weights=None, classes=1)
m.load_state_dict({k: v.float() for k, v in state.items()})
m.eval()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
K, C = np.load(ROOT / "data/cache/kvasir_192.npz"), np.load(ROOT / "data/cache/cvc_192.npz")
out = {}
for name, X, Y in [("kvasir_test", K["Xte"], K["Yte"]), ("cvc_clinicdb", C["X"], C["Y"])]:
    z = np.load(R / f"per_image_{name}.npz")
    d, u = z["dice"], z["uncertainty"]
    miss = np.where(d < 0.05)[0]
    flag_thr = np.quantile(u, 0.9)
    res = {"n": int(len(d)), "failures_dice_below_0.5": int((d < 0.5).sum()), "complete_misses_dice_below_0.05": int(len(miss)),
           "gt_polyp_area_pct_median_all": float(100 * np.median(Y.mean((1, 2))))}
    if len(miss):
        x = (torch.tensor(X[miss]).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD
        with torch.no_grad():  # same prediction as the evaluation: mean of 4 flipped versions
            p = torch.stack([torch.sigmoid(m(x)), torch.sigmoid(m(x.flip(3))).flip(3),
                             torch.sigmoid(m(x.flip(2))).flip(2),
                             torch.sigmoid(m(x.flip(2).flip(3))).flip(3).flip(2)]).mean(0)[:, 0].numpy()
        res.update({"complete_misses_with_empty_prediction": int(((p > 0.5).mean((1, 2)) < 0.001).sum()),
                    "gt_polyp_area_pct_median_misses": float(100 * np.median(Y[miss].mean((1, 2)))),
                    "complete_misses_with_uncertainty_below_median": int((u[miss] < np.median(u)).sum()),
                    "complete_misses_flagged_by_top10pct_uncertainty": int((u[miss] >= flag_thr).sum())})
    out[name] = res
json.dump(out, open(R / "failure_analysis.json", "w"), indent=2)
print(json.dumps(out, indent=1))
