"""Build resized arrays from the downloaded datasets.

- Kvasir-SEG (Jha et al., 2020), 1,000 colonoscopy images with polyp masks,
  Hugging Face mirror kowndinya23/Kvasir-SEG (880 train / 120 validation).
  The 120 "validation" images are used as the internal test set; 10% of the 880
  are held out (seeded) for model selection.
- CVC-ClinicDB (Bernal et al., 2015), 612 frames from 31 colonoscopy videos,
  Hospital Clinic of Barcelona: external test set, never used for training.

Usage: python src/prepare.py --size 192
"""
import argparse
import glob
import io
import pathlib

import numpy as np
import pandas as pd
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--size", type=int, default=192)
a = ap.parse_args()
S = a.size
OUT = ROOT / "data" / "cache"
OUT.mkdir(parents=True, exist_ok=True)


def prep(img, mask):
    img = np.asarray(img.convert("RGB").resize((S, S), Image.BILINEAR), dtype=np.uint8)
    m = np.asarray(mask.convert("L").resize((S, S), Image.NEAREST)) > 127
    return img, m.astype(np.uint8)


def from_parquet(path):
    d = pd.read_parquet(path)
    X, Y = zip(*[prep(Image.open(io.BytesIO(r.image["bytes"])), Image.open(io.BytesIO(r.annotation["bytes"])))
                 for r in d.itertuples()])
    return np.stack(X), np.stack(Y), d.name.tolist()


Xtr, Ytr, ntr = from_parquet(glob.glob(str(ROOT / "data/hf/data/train-*.parquet"))[0])
Xte, Yte, nte = from_parquet(glob.glob(str(ROOT / "data/hf/data/validation-*.parquet"))[0])
assert not set(ntr) & set(nte), "train and test images overlap"
rng = np.random.RandomState(0)
perm = rng.permutation(len(Xtr))
nval = len(Xtr) // 10
val, tr = perm[:nval], perm[nval:]
np.savez_compressed(OUT / f"kvasir_{S}.npz", Xtr=Xtr[tr], Ytr=Ytr[tr], Xval=Xtr[val], Yval=Ytr[val],
                    Xte=Xte, Yte=Yte, names_te=np.array(nte))

cvc = ROOT / "data/cvc/CVC-ClinicDB"
files = sorted(glob.glob(str(cvc / "Original" / "*.png")), key=lambda f: int(pathlib.Path(f).stem))
Xc, Yc = zip(*[prep(Image.open(f), Image.open(cvc / "Ground Truth" / pathlib.Path(f).name)) for f in files])
np.savez_compressed(OUT / f"cvc_{S}.npz", X=np.stack(Xc), Y=np.stack(Yc))
print({"train": len(tr), "val": len(val), "test_kvasir": len(Xte), "test_cvc": len(Xc),
       "polyp_fraction_kvasir_test": float(Yte.mean()), "polyp_fraction_cvc": float(np.stack(Yc).mean())})
