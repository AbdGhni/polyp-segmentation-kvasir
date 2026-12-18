"""CVC-ClinicDB frames come from video sequences, so frames are correlated.
This script recomputes the CVC-ClinicDB intervals with a cluster bootstrap over
sequences (sequence_id from the mirror's metadata.csv) and reports the spread
of Dice across sequences. Writes results/sequence_analysis.json.

The order of per_image_cvc_clinicdb.npz follows src/prepare.py (frames sorted
by numeric frame id)."""
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = ROOT / "results"
meta = pd.read_csv(ROOT / "data/cvc/metadata.csv").sort_values("frame_id").reset_index(drop=True)
z = np.load(R / "per_image_cvc_clinicdb.npz")
d, iou = z["dice"], z["iou"]
assert len(meta) == len(d)
seq = meta.sequence_id.values
ids = np.unique(seq)
rows = {s: np.where(seq == s)[0] for s in ids}
rng = np.random.RandomState(0)
bd, bi, bf = [], [], []
for _ in range(2000):
    pick = np.concatenate([rows[s] for s in rng.choice(ids, len(ids), replace=True)])
    bd.append(d[pick].mean())
    bi.append(iou[pick].mean())
    bf.append((d[pick] < 0.5).mean())
per_seq = pd.DataFrame({"sequence_id": seq, "dice": d}).groupby("sequence_id").dice.agg(["count", "mean"])
fails = pd.Series(d < 0.5).groupby(seq).sum()
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
out = {"n_frames": int(len(d)), "n_sequences": int(len(ids)),
       "dice_mean": float(d.mean()), "dice_ci95_sequence_bootstrap": ci(bd),
       "iou_ci95_sequence_bootstrap": ci(bi),
       "failure_rate": float((d < 0.5).mean()), "failure_rate_ci95_sequence_bootstrap": ci(bf),
       "dice_mean_over_sequences": float(per_seq["mean"].mean()),
       "dice_per_sequence_min": float(per_seq["mean"].min()), "dice_per_sequence_max": float(per_seq["mean"].max()),
       "sequences_with_mean_dice_below_0.5": int((per_seq["mean"] < 0.5).sum()),
       "largest_share_of_failures_in_one_sequence": [int(fails.idxmax()), int(fails.max()), int((d < 0.5).sum())]}
# Kvasir internal test: binomial interval for the failure rate (Wilson)
k = np.load(R / "per_image_kvasir_test.npz")["dice"]
from statsmodels.stats.proportion import proportion_confint
lo, hi = proportion_confint(int((k < 0.5).sum()), len(k), method="wilson")
out["kvasir_failure_rate"] = float((k < 0.5).mean())
out["kvasir_failure_rate_ci95_wilson"] = [float(lo), float(hi)]
json.dump(out, open(R / "sequence_analysis.json", "w"), indent=2)
print(json.dumps(out, indent=1))
