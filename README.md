# Image Manipulation Localization

Finds the edited pixels in a photograph and writes a manipulation mask. Each
flagged pixel also gets a type: inserted object, removed object, or altered
background.

![Web demo on an edited photo](docs/web_gradio.png)

*An edited photo. The inserted person is marked in red. Suspicion score: 0.87.*

![Web demo with nothing flagged](docs/web_gradio_original.png)

*A photo where nothing is flagged. Suspicion score: 0.01.*

## Folder tree

```
.
├── README.md
├── requirements.txt
├── app.py                          web demo (Gradio)
├── predict.py                      analyse one photo from the command line
├── evaluate.py                     test a checkpoint on a data folder
├── threshold.py                    threshold curve on a data folder
├── report.py                       print all saved test results as one table
├── train.py                        training, stages 1 and 2
├── train_v3.py                     training, stage 3 (recipes old and balanced)
├── download.py                     download weights, COCO, CASIA, CocoGlide
├── download_casia2_authentic.py    download the authentic CASIA v2 photos
├── make_synthetic.py               build the synthetic set from COCO
├── prepare_real.py                 convert CASIA and CocoGlide to image folders
├── prepare_casia2_v3.py            rebuild CASIA v2 with leak-free splits
├── lanjut.ps1                      run or resume all of stage 2
├── lanjut_v3.ps1                   run or resume all of stage 3
├── iml/
│   ├── data.py                     dataset class and augmentation
│   ├── forge.py                    synthetic insert, remove, background edits
│   ├── losses.py                   cross-entropy + batch-pooled Dice
│   ├── losses_v3.py                cross-entropy + per-image Dice
│   ├── metrics.py                  F1, IoU, AUC, image score
│   └── models.py                   the four networks
├── tests/
│   ├── test_core.py
│   └── test_v3.py
├── docs/                           screenshots
└── runs/                           logs and test results (JSON)
    ├── stage1/                     cnn, unet, dual_unet
    ├── stage2/                     rgb_unet, dual_unet
    └── stage3/                     dual_unet_old, dual_unet_balanced
```

`data/` is not in this repository because the datasets belong to their owners. The
trained `dual_unet` (recipe `balanced`) is on the [Releases page](https://github.com/FaisalFirdaus07/Image-Manipulation-Localization/releases).
The steps below recreate the data and the other checkpoints.

## Installation

Tested on Windows 11 with Python 3.11 and an NVIDIA GPU (CUDA 12.4).

```powershell
git clone https://github.com/FaisalFirdaus07/Image-Manipulation-Localization.git
cd Image-Manipulation-Localization
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Trained model

To use the web demo or `predict.py` without training, download the weights (146 MB)
from the repository folder:

```powershell
curl.exe -L -o runs\stage3\dual_unet_balanced\best.pt https://github.com/FaisalFirdaus07/Image-Manipulation-Localization/releases/download/v1.0/dual_unet_balanced.pt
```

Then go to step 3 (web demo) or step 4 (one photo). Steps 1 and 2 are only needed to
train or test the models.

## How to run

### 1. Prepare the data

```powershell
.venv\Scripts\python.exe download.py weights coco cocoglide casia2 casia1
.venv\Scripts\python.exe make_synthetic.py
.venv\Scripts\python.exe prepare_real.py casia2 casia1 casia1_native cocoglide
.venv\Scripts\python.exe download_casia2_authentic.py
.venv\Scripts\python.exe prepare_casia2_v3.py
```

Downloads continue where they stopped when a command is run again.

### 2. Train and test

```powershell
powershell -ExecutionPolicy Bypass -File .\lanjut_v3.ps1
```

This trains both stage 3 recipes, tests them on the four test sets and prints the
results table. It can be stopped with Ctrl+C; the next run continues from the last
finished epoch. `lanjut.ps1` does the same for stage 2.

To train or test one model only:

```powershell
.venv\Scripts\python.exe train_v3.py --model dual_unet --recipe balanced --resume
.venv\Scripts\python.exe evaluate.py runs\stage3\dual_unet_balanced\best.pt data\synthetic\test
.venv\Scripts\python.exe evaluate.py runs\stage3\dual_unet_balanced\best.pt data\casia2_v3\test --binary
.venv\Scripts\python.exe report.py
```

`--binary` is for sets whose masks only say edited or not (CASIA, CocoGlide).

### 3. Web demo

```powershell
.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:7860, upload a photo and click **Analyse**. Images stay on
the computer. The demo needs `runs/stage3/dual_unet_balanced/best.pt`: download it
as shown above, or train it in step 2.

On Windows the terminal may show `ConnectionResetError: [WinError 10054]` when a
browser tab is closed or refreshed. The demo keeps running.

### 4. One photo from the command line

```powershell
.venv\Scripts\python.exe predict.py photo.jpg --out results --threshold 0.5
```

This writes the mask, heatmap, type map and overlay as PNG files.

### 5. Tests

```powershell
.venv\Scripts\python.exe -m pytest tests
```

## Models

| Name | Description |
| --- | --- |
| `cnn` | Encoder-decoder CNN without skip connections (baseline) |
| `unet` | U-Net with the same layer widths, plus skip connections |
| `dual_unet` | U-Net with an ImageNet-pretrained ResNet34 on RGB and a ResNet18 on noise residuals (SRM filters and a Bayar constrained convolution) |
| `rgb_unet` | `dual_unet` without the noise stream (ablation) |

`cnn` against `unet` isolates the effect of skip connections. `rgb_unet` against
`dual_unet` isolates the effect of the noise stream.

## Loss

`L_total = L_seg + lambda * L_dice`, with lambda = 1.

- `L_seg` is pixel-wise cross-entropy over four classes. For images that only
  have a binary mask, it is binary cross-entropy on
  p(manipulated) = 1 - p(authentic).
- `L_dice` is 1 - Dice overlap. Edited regions are often a small part of the
  image, and cross-entropy alone favours predicting "authentic" everywhere.
- `losses.py` pools Dice over the batch, so a few large regions dominate it.
  `losses_v3.py` computes it per image, so small regions count as much as large ones.

## Data

| Set | Use | Mask |
| --- | --- | --- |
| Synthetic, from COCO val2017 | train / val / test, split by source photo | 4 classes |
| CASIA v2 (`data/casia2_v3`) | train / val / test, split by source photo | binary |
| CASIA v1 | cross-dataset test only | binary |
| CocoGlide (diffusion edits) | cross-dataset test only | binary |

### Public datasets and sources

| Dataset | Type of images | Used here | Source |
| --- | --- | --- | --- |
| COCO val2017 | Everyday photos with object outlines, all authentic | 5000 photos | [cocodataset.org](https://cocodataset.org), [paper](https://arxiv.org/abs/1405.0312) |
| CASIA v2 | Authentic photos, splicing and copy-move forgeries | 7001 authentic, 2496 forged | [paper](https://doi.org/10.1109/ChinaSIP.2013.6625374), copies on Hugging Face: [forged](https://huggingface.co/datasets/KhangTruong/Casia-v2.0-Fake), [authentic](https://huggingface.co/datasets/KhangTruong/Casia-v2.0) |
| CASIA v1 | Authentic photos, splicing and copy-move forgeries | 800 authentic, 920 forged | [paper](https://doi.org/10.1109/ChinaSIP.2013.6625374), copy on [Hugging Face](https://huggingface.co/datasets/ThaneJoss/CASIAv1) |
| CocoGlide | COCO photos with a region regenerated by the GLIDE diffusion model, and their originals | 101 authentic, 101 forged | [TruFor project](https://github.com/grip-unina/TruFor), [paper](https://arxiv.org/abs/2212.10957) |

- **Splicing** pastes a region from another photo. **Copy-move** copies a region
  within the same photo.
- **CASIA v1 and v2** were published by Dong, Wang and Tan (CASIA Image Tampering
  Detection Evaluation Database, ChinaSIP 2013).
- **CocoGlide** was published with TruFor by GRIP, University Federico II of Naples.
- In the CASIA v2 copy used here, all authentic photos are JPEG and most forged
  ones are TIFF, so the file format alone could reveal the label. The `balanced`
  recipe reduces this by JPEG-compressing most TIFF files during training.

| CASIA v2 split | Authentic | Splicing | Copy-move |
| --- | --- | --- | --- |
| Train | 6300 | 360 | 1435 |
| Validation | 301 | 61 | 240 |
| Test | 400 | 143 | 257 |

The datasets are not redistributed here. Check the terms of each source before use.

### Preparation notes

- **CocoGlide** is also built from COCO val2017, and 411 of its 512 photos are in
  the synthetic training split. Only the 101 unseen photos are used for results.
- **Compression:** in the synthetic set, authentic images pass through the same
  JPEG step as the forged ones, so compression alone does not give the answer away.
- **Rescaling:** half of the training images are randomly rescaled (0.5-2.5x).
  Stage 1 had no rescaling, and `dual_unet` then marked about 80% of the area of
  authentic CASIA v1 photos, because the packaged copy had been enlarged to
  832x832. `data/casia1_native` holds the same photos at 384x256.
- **Leak-free split:** the packaged CASIA v2 split shared source photos between
  train and validation, and CASIA v1 reuses many CASIA v2 photos.
  `prepare_casia2_v3.py` groups images by source id and by near-duplicate hash
  before splitting (train: 1795 forged and 6300 authentic images). Stage 2 was
  trained before this fix, so its CASIA v1 scores may be too high.

## Results

Both recipes train `dual_unet` on the same clean split for the same number of
steps. `old` uses forged CASIA images only. `balanced` adds authentic CASIA
photos, draws half of each epoch from CASIA, uses the per-image Dice and
JPEG-compresses most TIFF files.

| Test set | F1 `old` | F1 `balanced` | F1 flag-all | AUC `old` | AUC `balanced` |
| --- | --- | --- | --- | --- | --- |
| Synthetic | 0.737 | 0.728 | 0.317 | 0.951 | 0.945 |
| CASIA v1 native | 0.253 | 0.469 | 0.152 | 0.683 | 0.745 |
| CASIA v2 | 0.133 | 0.292 | 0.165 | 0.634 | 0.687 |
| CocoGlide | 0.243 | 0.357 | 0.390 | 0.805 | 0.740 |

F1 is the mean over forged images at threshold 0.5. "Flag-all" marks every pixel
as edited; a useful model must beat it. AUC separates forged from authentic
images. Each recipe was trained once (one seed), and the effects of the separate
changes in `balanced` were not measured.

### Threshold

The default threshold is 0.5. A stricter value of 0.75 was chosen on the
validation sets only: the highest multiple of 0.05 that keeps F1 within 5% of the
best value on both of them. It was then checked once on the test sets.

| Test set | F1 at 0.5 | F1 at 0.75 | False alarms at 0.5 | False alarms at 0.75 |
| --- | --- | --- | --- | --- |
| Synthetic | 0.728 | 0.705 | 27.2% | 15.6% |
| CASIA v1 native | 0.469 | 0.437 | 38.9% | 28.7% |
| CASIA v2 | 0.292 | 0.264 | 30.0% | 21.2% |
| CocoGlide | 0.357 | 0.298 | 37.6% | 31.7% |

"False alarms" is the share of authentic photos with more than 1% of the area
flagged. The validation curve can be reproduced with:

```powershell
.venv\Scripts\python.exe threshold.py data\casia2_v3\val --binary
.venv\Scripts\python.exe threshold.py data\synthetic\val --limit 600
```

## Limits

- On the CASIA v2 test set, `balanced` almost completely misses 53% of the forged
  images (F1 below 0.05). A low score does not mean that a photo is authentic.
- Copy-move (F1 0.184) is harder than splicing (F1 0.485) on CASIA v2.
- `balanced` raises more false alarms than `old` on authentic photos.
- On CocoGlide, `balanced` scores below the flag-all mask. Edits made by
  generative AI are not in the training data.
- The synthetic removals use classical inpainting and patch cloning.
- Resizing, screenshots and messaging apps weaken the traces.
- When a background is replaced, the pixels labelled as edited are the
  background. The model cannot know which part the photographer considers original.
- The output is a lead for a human examiner. It does not prove manipulation.
