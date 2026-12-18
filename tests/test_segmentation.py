import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def per_image():
    src = (ROOT / "src" / "train_eval.py").read_text()
    ns = {"np": np}
    exec(src[src.index("def per_image"):src.index("history, best")], ns)
    return ns["per_image"]


def test_dice_perfect_and_empty():
    f = per_image()
    g = np.zeros((2, 8, 8), dtype=np.uint8)
    g[0, 2:5, 2:5] = 1
    d, i = f(g.copy(), g)
    assert np.allclose(d, 1) and np.allclose(i, 1)  # second image: both empty -> 1 by convention


def test_dice_miss_is_zero():
    f = per_image()
    g = np.zeros((1, 8, 8), dtype=np.uint8)
    g[0, 2:5, 2:5] = 1
    d, _ = f(np.zeros_like(g), g)
    assert d[0] == 0


def test_reported_metrics_consistent():
    m = json.load(open(ROOT / "results" / "metrics.json"))
    for k in ["kvasir_test", "cvc_clinicdb_external"]:
        lo, hi = m[k]["dice_ci95"]
        assert lo <= m[k]["dice_mean"] <= hi
    assert m["kvasir_test"]["n"] == 120 and m["cvc_clinicdb_external"]["n"] == 612


def test_weights_parts_present():
    assert len(list((ROOT / "results").glob("unet_resnet18_fp16.pt.part*"))) >= 2
