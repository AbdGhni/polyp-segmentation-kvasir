"""Gradio demo: segment a polyp in a colonoscopy image and show where the
model is unsure (disagreement between 4 flipped predictions).

Run from the repository root: python demo/app.py
Weights: results/unet_resnet18_fp16.pt.part* (joined at load time). If data/cache/ exists (after
src/prepare.py), test images are offered as examples.
"""
import io
import pathlib

import gradio as gr
import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
SIZE = 192
model = smp.Unet("resnet18", encoder_weights=None, classes=1)
# fp16 weights split into parts under 9 MB (GitHub web upload); joined back here
parts = sorted((ROOT / "results").glob("unet_resnet18_fp16.pt.part*"), key=lambda f: int(f.suffix[5:]))
state = torch.load(io.BytesIO(b"".join(f.read_bytes() for f in parts)), map_location="cpu")
model.load_state_dict({k: v.float() for k, v in state.items()})
model.eval()
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

EXAMPLES = []
cache = ROOT / "data/cache"
if (cache / f"cvc_{SIZE}.npz").exists():
    ex_dir = ROOT / "data" / "demo_examples"
    ex_dir.mkdir(exist_ok=True)
    K = np.load(cache / f"kvasir_{SIZE}.npz")
    C = np.load(cache / f"cvc_{SIZE}.npz")
    for name, arr in [("kvasir_test_0", K["Xte"][0]), ("kvasir_test_5", K["Xte"][5]),
                      ("cvc_clinicdb_100", C["X"][100]), ("cvc_clinicdb_400", C["X"][400])]:
        p = ex_dir / f"{name}.png"
        Image.fromarray(arr).save(p)
        EXAMPLES.append(str(p))


def segment(img, threshold):
    if img is None:
        return None, None, ""
    im = Image.fromarray(img).convert("RGB")
    small = np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR)) / 255.0
    x = torch.tensor(((small - MEAN) / STD).transpose(2, 0, 1)[None], dtype=torch.float32)
    with torch.no_grad():
        ps = [torch.sigmoid(model(x)),
              torch.sigmoid(model(x.flip(3))).flip(3),
              torch.sigmoid(model(x.flip(2))).flip(2),
              torch.sigmoid(model(x.flip(2).flip(3))).flip(3).flip(2)]
    P = torch.cat(ps)[:, 0].numpy()
    prob, sd = P.mean(0), P.std(0)
    mask = prob > threshold
    over = (small * 255).astype(np.uint8).copy()
    over[mask] = (0.5 * over[mask] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    unc = (np.clip(sd / 0.5, 0, 1) * 255).astype(np.uint8)
    unc_rgb = np.stack([unc, (unc * 0.3).astype(np.uint8), np.zeros_like(unc)], -1)  # black = agreement, red = disagreement
    from scipy.ndimage import binary_dilation
    region = binary_dilation(mask, iterations=5) if mask.any() else np.ones_like(mask)  # same as the evaluation
    area = 100 * mask.mean()
    msg = (f"Predicted polyp area: {area:.1f}% of the image. Mean disagreement between flipped predictions "
           f"over the polyp and a 5-pixel band: {sd[region].mean():.3f} "
           "(higher = less reliable; on CVC-ClinicDB the 10% most uncertain images scored above 0.197). "
           "An empty prediction gets a low score: a missed polyp is not flagged.")
    up = lambda a: np.asarray(Image.fromarray(a).resize(im.size, Image.NEAREST))
    return up(over), up(unc_rgb), msg


with gr.Blocks(title="Polyp segmentation") as app:
    gr.Markdown("# Polyp segmentation in colonoscopy images, with an uncertainty map\n"
                "U-Net (ResNet-18 encoder) trained on Kvasir-SEG. Green: predicted polyp. Uncertainty map: black = the flipped predictions agree, red = "
                "they disagree. Research demo, not a medical device.")
    with gr.Row():
        inp = gr.Image(label="Colonoscopy image", height=300)
        out = gr.Image(label="Predicted polyp (green)", height=300)
        unc = gr.Image(label="Uncertainty (red = disagreement)", height=300)
    thr = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Probability threshold")
    msg = gr.Markdown()
    if EXAMPLES:
        gr.Examples(EXAMPLES, inputs=inp, label="Test images (Kvasir-SEG test split and CVC-ClinicDB)")
    inp.change(segment, [inp, thr], [out, unc, msg])
    thr.change(segment, [inp, thr], [out, unc, msg])

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", server_port=7867)
