"""Train a U-Net (ImageNet-pretrained ResNet-18 encoder) on Kvasir-SEG and
evaluate it on the Kvasir test images and on CVC-ClinicDB (another hospital).

Per-image Dice and IoU at threshold 0.5, with test-time augmentation (TTA: 4
flips). Per-image uncertainty = mean disagreement between the 4 TTA
predictions over the predicted polyp and its border; it is used to flag images
for review.

Usage: python src/train_eval.py --epochs 20
"""
import argparse
import json
import os
import pathlib
import time

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from scipy.ndimage import binary_dilation

ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--size", type=int, default=192)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--eval_only", action="store_true", help="evaluate the included weights, no training")
a = ap.parse_args()
torch.manual_seed(a.seed)
np.random.seed(a.seed)
torch.set_num_threads(os.cpu_count())
DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

K = np.load(ROOT / f"data/cache/kvasir_{a.size}.npz")
C = np.load(ROOT / f"data/cache/cvc_{a.size}.npz")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_t(X):
    return (torch.tensor(X).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD


def augment(x, y):
    if np.random.rand() < 0.5:
        x, y = x.flip(3), y.flip(3)
    if np.random.rand() < 0.5:
        x, y = x.flip(2), y.flip(2)
    k = np.random.randint(4)
    x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
    x = x * (1 + 0.2 * (torch.rand(x.size(0), 1, 1, 1) - 0.5)) + 0.2 * (torch.rand(x.size(0), 1, 1, 1) - 0.5)
    return x, y


model = smp.Unet("resnet18", encoder_weights="imagenet", classes=1).to(DEV)
dice_loss = smp.losses.DiceLoss("binary")
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
Xtr, Ytr = to_t(K["Xtr"]), torch.tensor(K["Ytr"]).float().unsqueeze(1)
Xval, Yval = to_t(K["Xval"]), K["Yval"]


def predict(X, tta=True, bs=16):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = X[i:i + bs].to(DEV)
            ps = [torch.sigmoid(model(x))]
            if tta:
                ps.append(torch.sigmoid(model(x.flip(3))).flip(3))
                ps.append(torch.sigmoid(model(x.flip(2))).flip(2))
                ps.append(torch.sigmoid(model(x.flip(2).flip(3))).flip(3).flip(2))
            outs.append(torch.stack(ps, 1)[:, :, 0].cpu().numpy())
    return np.concatenate(outs)  # (n, n_tta, H, W)


def per_image(pred, gt):
    p, g = pred.astype(bool), gt.astype(bool)
    inter = (p & g).sum((1, 2))
    ps, gs = p.sum((1, 2)), g.sum((1, 2))
    union = (p | g).sum((1, 2))
    dice = np.where(ps + gs > 0, 2 * inter / np.maximum(ps + gs, 1), 1.0)
    iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    return dice, iou


history, best, best_state = [], -1, None
if a.eval_only:
    import io
    parts = sorted(OUT.glob("unet_resnet18_fp16.pt.part*"), key=lambda f: int(f.suffix[5:]))
    best_state = {k: v.float() for k, v in torch.load(io.BytesIO(b"".join(f.read_bytes() for f in parts)),
                                                     map_location="cpu").items()}
    model.load_state_dict(best_state)
    best = float(per_image(predict(Xval, tta=False)[:, 0] > 0.5, Yval)[0].mean())
for ep in range(0 if a.eval_only else a.epochs):
    model.train()
    t0, tot = time.time(), 0.0
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(perm), a.bs):
        idx = perm[i:i + a.bs]
        x, y = augment(Xtr[idx], Ytr[idx])
        x, y = x.to(DEV), y.to(DEV)
        logit = model(x)
        loss = dice_loss(logit, y) + F.binary_cross_entropy_with_logits(logit, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item() * len(idx)
    sched.step()
    pv = predict(Xval, tta=False)[:, 0] > 0.5
    vd = per_image(pv, Yval)[0].mean()
    history.append({"epoch": ep + 1, "train_loss": tot / len(Xtr), "val_dice": float(vd),
                    "sec": round(time.time() - t0, 1)})
    print(history[-1], flush=True)
    if vd > best:
        best, best_state = vd, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_state)
if a.eval_only:
    prev = json.load(open(OUT / "metrics.json"))
    history = prev.get("history", [])
# fp16 weights, split into parts under 9 MB so they can be uploaded through GitHub's web interface
import io
buf = io.BytesIO()
torch.save({k: v.half() for k, v in best_state.items()}, buf)
data = buf.getvalue()
if not a.eval_only:
    for old in OUT.glob("unet_resnet18_fp16.pt*"):
        old.unlink()
    for j in range(0, len(data), 9_000_000):
        (OUT / f"unet_resnet18_fp16.pt.part{j // 9_000_000}").write_bytes(data[j:j + 9_000_000])


def boot_ci(v, n=2000):
    rng = np.random.RandomState(0)
    m = [v[rng.randint(0, len(v), len(v))].mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def evaluate(X, Y, name):
    P = predict(to_t(X))  # (n, 4, H, W)
    single = P[:, 0] > 0.5
    mean = P.mean(1)
    tta = mean > 0.5
    d1, i1 = per_image(single, Y)
    d, i = per_image(tta, Y)
    # uncertainty: mean std across TTA predictions over the predicted polyp and a 5-pixel band around it;
    # when nothing is predicted, the whole-image mean (a different scale: empty predictions score low)
    region = np.stack([binary_dilation(t, iterations=5) for t in tta])
    sd = P.std(1)
    unc = np.array([s[r].mean() if r.any() else s.mean() for s, r in zip(sd, region)])
    rho, pval = spearmanr(unc, d)
    k = int(round(0.1 * len(d)))
    keep = np.argsort(unc)[: len(d) - k]
    flagged = np.argsort(unc)[len(d) - k:]
    res = {"n": int(len(d)), "dice_mean": float(d.mean()), "dice_ci95": boot_ci(d),
           "iou_mean": float(i.mean()), "iou_ci95": boot_ci(i), "dice_median": float(np.median(d)),
           "dice_without_tta": float(d1.mean()), "iou_without_tta": float(i1.mean()),
           "share_dice_below_0.5": float((d < 0.5).mean()),
           "uncertainty_vs_dice_spearman": float(rho), "uncertainty_vs_dice_p": float(pval),
           "flag_10pct_most_uncertain": {"n_flagged": k, "dice_kept": float(d[keep].mean()),
                                         "dice_flagged": float(d[flagged].mean()),
                                         "share_of_failures_flagged": float(
                                             (d[flagged] < 0.5).sum() / max((d < 0.5).sum(), 1))}}
    np.savez_compressed(OUT / f"per_image_{name}.npz", dice=d, iou=i, uncertainty=unc)
    return res, mean


results = {"config": vars(a), "best_val_dice": float(best), "history": history,
           "n_train": int(len(Xtr)), "n_val": int(len(Xval))}
results["kvasir_test"], mk = evaluate(K["Xte"], K["Yte"], "kvasir_test")
results["cvc_clinicdb_external"], mc = evaluate(C["X"], C["Y"], "cvc_clinicdb")
np.savez_compressed(OUT / "examples_predictions.npz", kvasir_prob=mk[:12].astype(np.float16),
                    cvc_prob=mc[:12].astype(np.float16))
with open(OUT / "metrics.json", "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps({k: v for k, v in results.items() if k not in ("history",)}, indent=1))
