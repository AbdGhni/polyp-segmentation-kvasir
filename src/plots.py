"""Figures: Dice distribution on both test sets, uncertainty vs Dice, and
example predictions (from results/*.npz and data/cache)."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = ROOT / "results"
m = json.load(open(R / "metrics.json"))
sets = [("kvasir_test", "Kvasir-SEG test (same source)", "kvasir_test"),
        ("cvc_clinicdb", "CVC-ClinicDB (other dataset)", "cvc_clinicdb_external")]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for f, label, key in sets:
    z = np.load(R / f"per_image_{f}.npz")
    axes[0].hist(z["dice"], bins=np.linspace(0, 1, 21), alpha=0.6, label=f"{label}, mean {m[key]['dice_mean']:.3f}",
                 edgecolor="black", weights=np.full(len(z["dice"]), 100 / len(z["dice"])))
    axes[1].scatter(z["uncertainty"], z["dice"], s=8, alpha=0.5,
                    label=f"{label}, Spearman {m[key]['uncertainty_vs_dice_spearman']:.2f}")
axes[0].set_xlabel("Dice per image")
axes[0].set_ylabel("% of images in the test set")
axes[0].legend(fontsize=7)
axes[0].set_title("Dice per image", fontsize=10)
axes[1].set_xlabel("uncertainty (mean disagreement of 4 flipped predictions)")
axes[1].set_ylabel("Dice")
axes[1].legend(fontsize=7)
axes[1].set_title("Uncertain images often fail, but confident misses exist (Dice 0)", fontsize=10)
fig.tight_layout()
fig.savefig(R / "dice_and_uncertainty.png", dpi=150)

# Example predictions: best, median and worst on each test set
cache = ROOT / "data/cache"
if (cache / "cvc_192.npz").exists():
    K, C = np.load(cache / "kvasir_192.npz"), np.load(cache / "cvc_192.npz")
    ex = np.load(R / "examples_predictions.npz")
    fig, axes = plt.subplots(2, 6, figsize=(12, 5.0))
    for row, (X, Y, P, f, label) in enumerate([(K["Xte"], K["Yte"], ex["kvasir_prob"], "kvasir_test", "Kvasir test"),
                                               (C["X"], C["Y"], ex["cvc_prob"], "cvc_clinicdb", "CVC-ClinicDB")]):
        d = np.load(R / f"per_image_{f}.npz")["dice"][: len(P)]
        for j, i in enumerate(np.argsort(-d)[[0, len(d) // 2, -1]]):
            axes[row, 2 * j].imshow(X[i])
            axes[row, 2 * j].contour(Y[i], levels=[0.5], colors="yellow", linewidths=1)
            axes[row, 2 * j].set_title(f"{label}\nground truth", fontsize=7)
            axes[row, 2 * j + 1].imshow(X[i])
            axes[row, 2 * j + 1].contour(P[i].astype(float) > 0.5, levels=[0.5], colors="lime", linewidths=1)
            axes[row, 2 * j + 1].set_title(f"prediction\nDice {d[i]:.2f}", fontsize=7)
    for a in axes.ravel():
        a.axis("off")
    fig.suptitle("Best, median and worst of the first 12 test images (yellow: ground truth, green: prediction)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(R / "examples.png", dpi=130)
print("ok")
