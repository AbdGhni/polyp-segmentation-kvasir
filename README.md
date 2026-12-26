# Polyp segmentation in colonoscopy: what happens on another dataset, and can the model tell when it fails?

A polyp segmentation model trained on one public dataset often looks excellent on its own test split. This project trains a U-Net on Kvasir-SEG, tests it on another dataset (CVC-ClinicDB: different hospital, device, era and annotation protocol, never seen in training), and checks whether a simple uncertainty score, the disagreement between flipped predictions, points to the images where the model fails.

Research project on public data. Not a medical device.

![Examples](results/examples.png)

*Images: Kvasir-SEG (Jha et al., 2020) and CVC-ClinicDB (Bernal et al., 2015), research and educational use only.*

## Data and setup

- **Training data:** Kvasir-SEG (Jha et al., 2020), 1,000 colonoscopy images with polyp masks from Vestre Viken hospitals, Norway, via the Hugging Face mirror `kowndinya23/Kvasir-SEG` (880 / 120 split). 792 images for training, 88 (seeded) for choosing the epoch; the mirror's 120 other images are the internal test set.
- **External test set:** CVC-ClinicDB (Bernal et al., 2015), 612 frames from 31 colonoscopy sequences of 23 patients according to the authors (the mirror lists 29 sequence IDs), Hospital Clinic of Barcelona, via `berkaytrhn/cvc-clinicdb`. Never used for training or model selection.
- **Model:** U-Net with an ImageNet-pretrained ResNet-18 encoder (segmentation-models-pytorch), images resized to 192 x 192, Dice + binary cross-entropy loss, flips, rotations and light brightness changes, AdamW, 20 epochs on a 2-core CPU (about 35 minutes), best epoch on the 88 validation images.
- **Prediction:** mean of 4 flipped versions of the image (test-time augmentation, TTA), threshold 0.5.
- **Uncertainty score:** for each image, the mean standard deviation of the 4 flipped predictions over the predicted polyp and a 5-pixel band around it (the whole-image mean if nothing is predicted, which gives empty predictions a low score). Flips are also training augmentations, so this is a weak proxy for model uncertainty.
- **Metrics:** Dice and IoU per image, averaged over images. 95% bootstrap intervals (2,000 resamples) over images for Kvasir-SEG, and over video sequences for CVC-ClinicDB, whose frames are correlated.

## Results

| Test set | Images | Dice (95% CI) | IoU (95% CI) | Median Dice | Images with Dice < 0.5 | Dice without TTA |
|---|---|---|---|---|---|---|
| Kvasir-SEG test (same source) | 120 | 0.876 (0.844-0.903) | 0.807 (0.771-0.839) | 0.934 | 5.8% | 0.865 |
| CVC-ClinicDB (other dataset) | 612 frames, 29 sequences | 0.801 (0.738-0.853) | 0.722 (0.651-0.783) | 0.909 | 11.8% | 0.782 |

Failure rates with 95% intervals: 5.8% (2.9-11.6%, Wilson) on Kvasir-SEG, 11.8% (6.7-18.8%, sequence bootstrap) on CVC-ClinicDB. Per sequence, CVC-ClinicDB mean Dice ranges from 0.09 to 0.97 (mean over sequences 0.769); 3 of the 29 sequences average below 0.5, and one sequence holds 16 of the 72 failures (`results/sequence_analysis.json`).

Uncertainty and errors (`results/metrics.json`, `results/failure_analysis.json`):

| Test set | Spearman(uncertainty, Dice) | Dice of the 10% most uncertain images | Dice of the other 90% | Failures caught by flagging the 10% (of all Dice < 0.5) |
|---|---|---|---|---|
| Kvasir-SEG test | -0.57 | 0.758 (12 flagged) | 0.889 | 2 of 7 |
| CVC-ClinicDB | -0.62 | 0.513 (61 flagged) | 0.832 | 27 of 72 |

![Dice and uncertainty](results/dice_and_uncertainty.png)

## What the results show

1. **On another dataset, the mean Dice drops by about 7.5 points and the failure rate roughly doubles**, although the intervals overlap once the correlation between video frames is taken into account (Kvasir 0.844-0.903, CVC-ClinicDB 0.738-0.853). The median barely moves (0.934 to 0.909): most polyps are still segmented well, and the losses concentrate in a few sequences. The shift mixes several factors (hospital, device and era, video frames instead of curated stills, smaller polyps: median 6.8% of the image against 11.7% in the Kvasir test set), which this experiment cannot separate.
2. **The uncertainty score is informative but not a safety net.** More uncertain images have lower Dice on both test sets (Spearman -0.57 and -0.62), and sending the 10% most uncertain CVC-ClinicDB images to a human removes the worst group (Dice 0.513 against 0.832 for the rest). But it catches only 27 of the 72 failures.
3. **The dangerous failures are confident misses.** On CVC-ClinicDB, 28 images have a Dice below 0.05. In 22 of them the model predicts (almost) no polyp at all (less than 0.1% of the image), and 18 of the 28 have an uncertainty below the median: flipped predictions agree that there is nothing there. Part of this comes from the definition, which scores empty predictions on the whole image. These missed polyps are small (median 2.5% of the image, against 6.8% for all CVC-ClinicDB polyps). An uncertainty computed around the predicted region cannot flag a polyp the model never sees; a detection-level check or a sensitivity target for small polyps would be needed.
4. **Test-time augmentation helps a little everywhere** (+1.0 Dice point on Kvasir, +1.9 on CVC-ClinicDB).

## Limitations

- 192 x 192 images, one architecture, one seed, no hyperparameter search: the absolute Dice is below published state of the art on Kvasir-SEG.
- CVC-ClinicDB has few independent units (29 sequences in the mirror), so its intervals are wide. The domain shift is not decomposed into its causes.
- The Kvasir-SEG 880/120 split comes from the mirror, was not checked against the official split list, and is not grouped by patient. A near-duplicate check (grayscale correlation) found no shared polyp between train and test.
- The uncertainty score only reflects disagreement under flips; it is not a calibrated probability of failure.
- Both datasets are mirrors on Hugging Face, not the official downloads; their contents were not checked image by image against the originals.

## Demo

`demo/app.py` (Gradio): upload a colonoscopy image (test images are offered as examples only after `data/download.py` and `src/prepare.py` have been run) and see the predicted polyp and the uncertainty map, with an adjustable threshold. The weights (`results/unet_resnet18_fp16.pt.part*`, 29 MB in fp16, split for upload) are joined at load time.

![Demo](results/demo.png)

*Demo image: Kvasir-SEG test split (Jha et al., 2020).*

## Run it

```bash
pip install -r requirements.txt
python data/download.py          # Kvasir-SEG and CVC-ClinicDB mirrors from Hugging Face
python src/prepare.py --size 192
python src/train_eval.py --epochs 20   # about 35 min on a 2-core CPU, a few minutes on a GPU
python src/failure_analysis.py
python src/sequence_analysis.py
python src/plots.py
pytest -q tests
python demo/app.py               # http://localhost:7867
```

Colab: `notebooks/polyp_segmentation_colab.ipynb` evaluates the included weights; set `TRAIN = True` to retrain.

## Licences and data

Code: MIT (`LICENSE`). The MIT licence covers the code only. Both datasets are for research and educational use only, commercial use forbidden: Kvasir-SEG (cite Jha et al., 2020) and CVC-ClinicDB (cite Bernal et al., 2015; https://polyp.grand-challenge.org/CVCClinicDB/). The images are not redistributed, apart from the example figure, the demo screenshot and six downsized test cases in `demo/cases/` (exported by `src/export_cases.py`, with on-screen exam dates hidden), and the weights in `results/unet_resnet18_fp16.pt.part*`, trained on Kvasir-SEG, are under the same non-commercial, research and education terms. The encoder was initialised with ImageNet-pretrained weights.

## Sources

- Jha D. et al., 2020. Kvasir-SEG: a segmented polyp dataset. MultiMedia Modeling (MMM).
- Bernal J. et al., 2015. WM-DOVA maps for accurate polyp highlighting in colonoscopy: validation vs. saliency maps from physicians. Computerized Medical Imaging and Graphics.
- Ronneberger O., Fischer P., Brox T., 2015. U-Net: convolutional networks for biomedical image segmentation. MICCAI.
- Wang G. et al., 2019. Aleatoric uncertainty estimation with test-time augmentation for medical image segmentation with convolutional neural networks. Neurocomputing.

## Author

Abdullah Ghani, Data & AI engineering student at ECE Paris, apprentice Data & AI engineer at Danone Research.
