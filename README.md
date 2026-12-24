# satellite-landcover: relative terrain height and contour lines from a single Sentinel-2 image

**CENG-481 Neural Network Group Project.** Team: Boran Yüzgeç, Başar Görgündür, Ahmet Yiğit Saltek, Esma Çalış.

The project trains a neural network that reads one optical satellite image and predicts the **shape of the terrain**:
- **Input:** Sentinel-2 L2A bands B02, B03, B04 and B08 at 10 m.
- **Output:** a per-pixel **relative elevation** map, i.e. height in metres relative to the mean of a 2.56 km window.

**Contour lines (izohips)** are then drawn from the prediction.
- **Training label:** the Copernicus GLO-30 Digital Elevation Model.
- **Study area:** central-southern Anatolia (Konya, Karaman, Mut).
- **Test tile:** Beyşehir, kept geographically separate from training and validation.

> This repository contains the **model part** of the project: data preparation, leakage-free splits, models, training,
> evaluation and large-area inference. The project was originally proposed as EuroSAT land-cover classification. It was
> later re-scoped to DEM regression; the repository name keeps the original title.

---

## Contents

1. [Why relative height?](#why-relative-height)
2. [Pipeline at a glance](#pipeline-at-a-glance)
3. [Repository layout](#repository-layout)
4. [Installation](#installation)
5. [Data](#data)
6. [Reproducing the results](#reproducing-the-results)
7. [Components in detail](#components-in-detail)
8. [Evaluation protocol and metrics](#evaluation-protocol-and-metrics)
9. [Results](#results)
10. [Using a trained model (inference and contours)](#using-a-trained-model)
11. [Tests](#tests)
12. [Known limitations](#known-limitations)
13. [References](#references)

---

## Why relative height?

A single image cannot tell whether a valley floor lies at 300 m or at 1,500 m above sea level, because both look the same.
What an image *does* reveal is **local shape**:
- slopes facing the sun are bright and slopes facing away are dark;
- drainage networks, ridges, field patterns and vegetation follow the relief.

The target is therefore the elevation with each patch's mean removed. This is exactly the information needed for contour
lines. Absolute heights can be restored later from one reference point if needed.

## Pipeline at a glance

```
ham.zip (team raw data)  ──┐
Planetary Computer (fixes) ├─► prepare.py ─► splits.py ─► patches.py ─► train.py ─► evaluate.py
Copernicus GLO-30, ESA WC ─┘   align to the     leakage-free  fixed val/test   U-Net etc.   metrics, per
                               10 m S2 grid,    world-coord   patches (team                 terrain class,
                               cloud/water/     splits, norm  contract format)              calibration
                               forest masks     statistics                       └─► infer.py ─► GeoTIFF + contours
```

## Repository layout

| Path | Purpose |
|---|---|
| `src/izohips/config.py` | Single source of truth: paths, scenes, sun angles, band order, mask bits, split codes |
| `src/izohips/prepare.py` | Reprojects DEM and WorldCover onto each tile's 10 m grid, writes image memmaps and per-pixel mask flags |
| `src/izohips/splits.py` | Leakage-free train/validation/test split in world coordinates, buffers, normalisation statistics, training-crop candidates |
| `src/izohips/patches.py` | Writes fixed validation and test patches in the team's data-contract format |
| `src/izohips/dataset.py` | On-the-fly random 256×256 training crops from memmaps, with augmentation; fixed-patch loader |
| `src/izohips/models.py` | Zero baseline, sliding-window pixel MLP, simple CNN, U-Net / U-Net++ (ImageNet encoders, corrected first layer) |
| `src/izohips/losses.py` | Patch-centred masked L1 + normalised gradient loss, multi-scale gradient matching, Laplace NLL (uncertainty), scale-invariant variant |
| `src/izohips/metrics.py` | MAE/RMSE at 10 m and 30 m, Spearman/Pearson, direction accuracy, slope and aspect errors |
| `src/izohips/train.py` | Training loop: AdamW, warm-up + cosine LR, bf16, channels-last, early stopping, atomic checkpoints, resume |
| `src/izohips/evaluate.py` | Evaluation on fixed patches: overall, per terrain class, forest-free, per land-cover class, amplitude and uncertainty calibration |
| `src/izohips/infer.py` | Seamless large-area prediction (least-squares window offsets + Hann blending) → GeoTIFF |
| `scripts/download_extra.py` | Downloads the scenes, DEM tiles, SCL masks and WorldCover tiles that were missing or corrupt in the raw archive |
| `scripts/qa_alignment.py` | Image–DEM co-registration check by hillshade correlation |
| `scripts/run_queue.sh`, `scripts/run_queue_fast.sh` | Full experiment plan (main models + ablations); resumable and skips finished runs |
| `scripts/make_figures.py` | Figures and `reports/RESULTS.md` from the finished runs |
| `tests/test_core.py` | Correctness tests (losses, models, metrics, leakage, stitching, calibration) |
| `reports/` | Data QA report, work report, research report, figures (Turkish) |
| `runs/<experiment>/` | Per-run `config.json`, `history.csv`, `summary.json`, `eval_*/metrics.json` (weights are not tracked) |
| `runs/experiments.csv` | One row per experiment: every hyper-parameter, seed and result |
| `docs/` | Technical review of the project plan (PDF) and the Turkish README |

## Installation

Tested with Python 3.10+, CUDA 12.4, on an NVIDIA RTX 4050 (6 GB). On a CPU everything runs except practical training.

```bash
git clone https://github.com/esmaesss/satellite-landcover.git
cd satellite-landcover
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt      # pinned versions; PyTorch CUDA 12.4 wheels
```

On Windows without WSL, use `.venv\Scripts\python` instead of `.venv/bin/python`.

## Data

The data is **not** stored in the repository: it is about 17 GB after processing. It is rebuilt from two sources.

1. **Team raw archive (`ham.zip`).** This is the archive shared by the team. Extract it so that the folder
   `data/raw_zip/ham/` contains `s2/` and `dem/`. The pipeline never modifies these files.
2. **Additional public data**, downloaded by `scripts/download_extra.py` from Microsoft Planetary Computer and the
   Copernicus / ESA buckets. No account is needed. This step repairs problems found in the raw archive (details in
   `reports/DATA_QA.md`):

| Problem in the raw archive | Fix |
|---|---|
| `36SVG/B03.tif` truncated (all 484 internal blocks unreadable) | Same scene re-downloaded, verified identical against the intact overviews |
| 36SWG / 36SWF scenes (17 Sep 2025) at the swath edge: only 15.5 % / 6 % valid | Full-coverage scenes from 11 Sep 2025 added; the 17 Sep scenes are kept as a second acquisition date |
| Test tile 36SUG missing | 12 Sep 2025 scene added (same datatake as 36SVG) |
| DEM coverage incomplete | 6 GLO-30 tiles added |
| No cloud / water masks | Scene Classification (SCL) bands and ESA WorldCover 2021 added |

| Scene | Role | Usable pixels |
|---|---|---|
| 36SVG 2025-09-12 (Konya) | train / validation | 99.5 % |
| 36SWG 2025-09-11 (Karaman) | train / validation | 99.8 % |
| 36SWF 2025-09-11 (Mut) | train / validation | 83.4 % (Mediterranean Sea masked) |
| 36SWG, 36SWF 2025-09-17 | second date, training only | 15.5 % / 6.0 % |
| 36SUG 2025-09-12 (Beyşehir) | **held-out test** | 94.0 % |

## Reproducing the results

```bash
export PYTHONPATH=src
.venv/bin/python scripts/download_extra.py --out data/extra   # ~3 GB download
.venv/bin/python -m izohips.prepare                           # alignment + masks          -> data/processed
.venv/bin/python scripts/qa_alignment.py                      # co-registration check      -> reports/qa
.venv/bin/python -m izohips.splits                            # splits + normalisation     -> data/processed
.venv/bin/python -m izohips.patches                           # fixed val/test patches     -> data/patches
.venv/bin/python -m pytest -q tests                           # correctness tests
./scripts/run_queue.sh                                        # all experiments (resumable)
.venv/bin/python scripts/make_figures.py                      # figures + reports/RESULTS.md
```

Single experiments:

```bash
.venv/bin/python -m izohips.train --name unet_r34 --model unet --epochs 40
.venv/bin/python -m izohips.evaluate --run unet_r34 --split test
```

Useful training flags:
- `--uncertainty`: Laplace output.
- `--lam`: gradient-loss weight.
- `--grad_scales 4`: multi-scale gradient matching.
- `--scale_invariant`.
- `--augment none|photometric|photometric+rot`.
- `--bands rgb`: drop NIR.
- `--no_pretrained`.
- `--encoder`.
- `--overfit N`: sanity check on N patches.

An interrupted run resumes automatically from `runs/<name>/last.pt`.

## Components in detail

### 1. Alignment and masks (`prepare.py`)
- **Reprojection:** GLO-30 tiles (EPSG:4326, 1 arc-second) are merged and reprojected **bilinearly** onto the exact
  Sentinel-2 10 m grid (UTM 36N, EPSG:32636). WorldCover uses **nearest-neighbour** resampling.
- **Reflectance:** converted with the processing-baseline-05.11 rule `(DN − 1000) / 10000`.
- **Mask flags:** every pixel gets bit flags for
  - image valid;
  - DEM valid;
  - cloud, shadow or snow (SCL 0, 1, 3, 8, 9, 10, 11);
  - water (SCL 6 or WorldCover 80);
  - tree cover;
  - built-up.
- **Co-registration check:** a hillshade computed from the DEM with each scene's real sun angle is correlated with the
  image over sub-pixel shifts. The best shifts are ≤ 1 px and point in inconsistent directions, so no correction was applied.

### 2. Leakage-free splits (`splits.py`)
Neighbouring Sentinel-2 tiles overlap by about 9.8 km. Random patch splits would leak nearly identical terrain into the
test set, so all splitting is done in **world coordinates**:
- **Test:** the part of tile 36SUG at least 2.56 km west of every training tile (x < 397,400 m). This gives 1,453 patches.
- **Validation:** 11 cells of 20.48 km, stratified by relief (flat, hilly, mountainous). This gives 690 patches.
- **Training:** everything else, with a 2.56 km buffer around the validation cells. Training crops are cut at random
  positions in every step. Each crop must be ≥ 90 % usable, and there are 1,026,373 candidate positions.
- **Normalisation statistics** come from training pixels only:
  - band means and standard deviations;
  - σ_h = 80.15 m (standard deviation of relative height);
  - σ_g = 1.72 m (standard deviation of neighbour differences).

An automatic test asserts that no training pixel lies within 2,560 m of any validation or test pixel. Training crops
are jittered by up to 15 px around their verified 256 px windows. They can therefore reach up to 150 m into the
buffer, but they never reach validation or test pixels, so the effective separation is at least 2.41 km. This is also
covered by a test.

### 3. Models (`models.py`)
| Model | Description | Parameters |
|---|---|---|
| `zero` | Predicts 0 everywhere (flat terrain); the trivial baseline for a mean-removed target | 0 |
| `mlp` | Pixel MLP over a 15×15 window, implemented as a convolution for efficiency | 0.30 M |
| `cnn` | Plain CNN, 3 pooling stages, ×8 upsampling | 1.39 M |
| `unet` | U-Net with a ResNet-34 ImageNet encoder and scSE decoder attention (`segmentation_models_pytorch`) | 24.6 M |

**First-layer fix.** For four input channels, `segmentation_models_pytorch` builds the first convolution by cycling the
ImageNet filters as `[R, G, B, R]·3/4`. Our storage order is (B, G, R, NIR), so the blue band would have been filtered as
"red". Inputs are therefore reordered to (R, G, B, NIR). The ImageNet R, G, B filters are put back on the R, G, B inputs (all four kept at the 3/4 scale, so the summed response
matches a 3-channel input), and the NIR filter is
initialised as the mean of the RGB filters. This is covered by a unit test.

### 4. Loss (`losses.py`)

```
L = mean |p − t| / σ_h  +  λ · mean |∇p − ∇t| / σ_g          (masked; p centred on the usable pixels)
```

- **Dimensionless terms:** both terms are O(1). A gradient term measured in raw metres would be about 46× too small to
  matter.
- **`--uncertainty`:** a second output channel log b turns the data term into a Laplace negative log-likelihood,
  `|r|/b + log b` (Kendall & Gal, 2017). The model then outputs a per-pixel error scale in metres.
- **`--grad_scales K`:** gradient matching on the residual at K scales of 10, 20, 40 and 80 m, as in MiDaS (Ranftl et al.,
  2022, Eq. 11).
- **`--scale_invariant`:** weights each patch by the inverse of its relief, so flat patches count as much as mountains.

### 5. Training (`train.py`)
- **Optimiser:** AdamW (lr 3e-4, weight decay 1e-4) with linear warm-up and a cosine schedule. Batch 16, 500 iterations
  per epoch, gradient clipping at 5.
- **Speed:** bf16 autocast plus channels-last memory format, measured at +13 % throughput.
- **Model selection:** the best model is chosen by validation MAE, with early stopping.
- **Augmentation:** photometric only (gain and offset). Rotations and flips are *off* because they change the apparent
  sun direction, which is a key cue for slope. The ablation confirms this: test MAE rises from 42.95 m to 49.28 m with
  them.
- **Checkpoints:** written atomically. Every run is appended to `runs/experiments.csv` with all settings.

### 6. Evaluation (`evaluate.py`)
- **Precision:** full fp32 prediction on the fixed patches.
- **Breakdowns:** metrics overall, per terrain class, for forest-free patches and per WorldCover class.
- **Amplitude calibration:** L1 training under ambiguity shrinks the predicted relief towards the median. One global
  amplitude factor is fitted on the **validation** set only (L1-optimal: the |p|-weighted median of t/p) and applied
  unchanged to the test set. Raw and calibrated scores are both reported.
- **Uncertainty calibration:** error is reported per predicted-b bin, together with the coverage of the central 90 %
  Laplace interval.

### 7. Large-area inference (`infer.py`)
1. **Overlapping windows:** the model runs on 256 px windows with a stride of 128.
2. **Offset solve:** each window's prediction is only defined up to an unknown offset, because it is mean-removed. The
   pairwise offset differences in the overlaps form a sparse least-squares system, solved jointly with `scipy` `lsqr`
   under a zero-sum gauge.
3. **Blending:** the windows are blended with Hann weights. The result is a seamless map.

A unit test reconstructs a synthetic surface from mean-removed windows to within 1 mm.

## Evaluation protocol and metrics

| Metric | Meaning |
|---|---|
| MAE, RMSE (10 m) | Height error in metres on the relative target |
| MAE30, RMSE30 | Same at 30 m (3×3 mean), the label's native resolution |
| Spearman ρ, Pearson r | Does the prediction get the *shape* (ordering of heights) right? |
| Direction accuracy | For pixel pairs 3 and 10 px apart: is the higher pixel identified? Pairs with \|Δh\| < 1 m are skipped; chance = 0.5 |
| Slope MAE (°), aspect MAE (°) | At 30 m; aspect only where slope > 2°. These directly measure contour-line quality |

**Test difficulty.** The test tile is much harder than validation:
- median patch relief is **97 m on test** versus **29 m on validation**;
- **85 %** of test patches are forested.

GLO-30 is a *surface* model, so the label over forest is the canopy top. Results are therefore always also reported
**per terrain class** (relief thresholds 19.1 m and 59.9 m) and for **forest-free** patches.

## Results

The final numbers are generated into `reports/RESULTS.md`. The full Turkish work report is `reports/RAPOR_CALISMA.md`.

All numbers are from the **held-out test tile 36SUG** (1,453 patches of 2.56 × 2.56 km). This tile was never used
for training or model selection.

| Model | Params | MAE [m] | RMSE [m] | Spearman ρ | Direction acc. | Slope err. [°] | Aspect err. [°] |
|---|---|---|---|---|---|---|---|
| Zero baseline (flat) | 0 | 87.38 | 105.63 | — | 0.5 (chance) | 15.74 | 93.8 |
| Pixel MLP (15×15) | 0.30 M | 86.89 | 105.03 | 0.228 | 0.589 | 13.62 | 74.2 |
| Simple CNN | 1.39 M | 62.90 | 76.62 | 0.626 | 0.752 | 6.80 | 46.3 |
| **U-Net ResNet-34** | 24.6 M | **31.48** | **39.42** | **0.860** | **0.836** | **4.76** | **31.9** |
| U-Net ResNet-34 + Laplace uncertainty | 24.6 M | 36.82 | 46.24 | 0.831 | 0.807 | 5.67 | 37.0 |

**By terrain (U-Net ResNet-34):**
- Flat: MAE 8.6 m, ρ 0.42.
- Hilly: 17.8 m, ρ 0.80.
- Mountainous: 37.4 m, ρ 0.93; mean patch relief there is 132 m.
- Forest-free patches: MAE 22.7 m.

**Validation versus test.** Validation MAE is 15.75 m, but test MAE is 31.48 m. The gap reflects terrain rather than
overfitting: median patch relief is 97 m on test versus 29 m on validation, and 85 % of test patches are forested.

**Uncertainty.** The raw Laplace intervals are over-confident: the 90 % interval covers 75.4 % of test pixels. One factor
fitted on validation (×1.825) gives **94.5 %** coverage on test, and the predicted b correlates with the actual error
(r = 0.50).

**Large-area demo (30.7 km × 30.7 km, test area).** Local detail (< 2.56 km) correlates at **r = 0.94** with GLO-30.
Relief at larger scales is not observable from a single image. If the 2.56 km trend comes from a coarse DEM and the
detail from the model, the MAE is **23.4 m**, compared with 68.7 m for the coarse DEM alone.

![Contour demo](reports/figures/fig7_izohips_demo.png)

**Ablations.** Each ablation changes one thing against a reference U-Net run with the same 8-epoch budget (test MAE
42.95 m). Full table in `reports/RESULTS.md`.

| Change | Test MAE [m] | Test slope err. [°] | Verdict |
|---|---|---|---|
| No ImageNet pre-training | 69.28 | 7.87 | largest single effect |
| Rotation / flip augmentation | 49.28 | 7.15 | harmful: changes the apparent sun direction |
| No gradient loss (λ = 0) | 44.83 | 6.89 | gradient term clearly improves terrain shape |
| RGB only (no NIR) | 44.32 | 6.16 | NIR helps modestly |
| Scale-invariant loss | 44.91 | 5.80 | no gain |
| Multi-scale gradient matching (MiDaS, K = 4) | 41.67 | 5.94 | mixed (worse on validation), within single-seed noise |

## Using a trained model

```bash
PYTHONPATH=src .venv/bin/python -m izohips.infer --run unet_r34 --scene sug_0912 \
    --row 5888 --col 384 --size 3072 --out outputs/demo.tif
```

**Output.** A single-band float32 GeoTIFF in EPSG:32636 at 10 m, holding relative height in metres.
- Models trained with `--uncertainty` also write `*_uncertainty.tif`, the Laplace scale b in metres.
- `--anchor_dem` restores absolute heights from GLO-30 for demonstrations only.

**Contours.** Draw contours with any GIS tool (QGIS: *Raster → Extraction → Contour*), or with
`matplotlib.pyplot.contour`. Choose a contour interval of at least **twice the validation MAE**. Finer intervals would
only draw noise.

Trained weights (`best.pt`, about 100 MB) are not tracked in git; ask the model team or retrain with the commands above.

## Tests

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q tests
```

The 20 tests (17 test functions; the model-shape test runs once for each of the 4 models) cover:
- **Losses:** zero loss up to an offset, gradient-loss value, masked pixels ignored, finite Laplace loss, multi-scale
  gradient consistency.
- **Models:** output shapes of all models, and that the first layer matches the ImageNet RGB filters.
- **Metrics:** perfect and inverted predictions; flat pairs skipped in direction accuracy; slope error not
  corrupted by masked neighbours.
- **Data:** no train pixel within 2.56 km of validation or test; training crops never touch validation or test; fixed
  patches are centred.
- **Calibration:** the L1 amplitude fit recovers a known scale; the uncertainty recalibration fixes a known
  over-confidence and restores 90 % coverage.
- **Inference:** large-area stitching is seamless.
- **Bookkeeping:** the experiment table stays rectangular when new settings are added.

The data tests need the processed data. The other tests run on synthetic tensors.

## Known limitations

- **Ill-posed problem.** The model learns *shape* far better than *amplitude*: correlations are high, but metre errors
  are still tens of metres in mountains. Amplitude calibration helps, but does not remove this.
- **Flat terrain.** In flat areas the image carries almost no height signal. Direction accuracy there is close to chance.
- **Surface model label.** GLO-30 is a DSM, so over forests and towns the label includes canopy and roof heights.
- **Resolution mismatch.** A 30 m label is learned at 10 m, so fine detail below about 30 m is interpolation.
- **Narrow domain.** The model is trained on one season (September 2025) and one region (central Anatolia).
  Generalisation to other climates and seasons is untested.
- **Single seed.** Each configuration was trained once, because of the single 6 GB GPU. Small differences between
  ablations may be noise.

## References

1. Leyva, Ortega, de Moura (2026). *Deep Learning Approaches to DEM Generation: Attention Mechanisms and Gradient-Based
   Loss Functions.* PFG. doi:10.1007/s41064-026-00393-y
2. Panagiotou et al. (2020). *Generating Elevation Surface from a Single RGB Remotely Sensed Image Using Deep Learning.*
   Remote Sensing 12(12):2002.
3. Ranftl et al. (2022). *Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-shot Cross-dataset
   Transfer.* IEEE TPAMI. arXiv:1907.01341
4. Kendall & Gal (2017). *What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?* NeurIPS.
5. Ronneberger, Fischer, Brox (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI.
6. Copernicus DEM GLO-30. © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS
   by the European Union and ESA.
7. Sentinel-2 L2A: contains modified Copernicus Sentinel data 2025. Accessed through Microsoft Planetary Computer.
8. ESA WorldCover 10 m 2021 v200 (Zanaga et al., 2022). CC BY 4.0.

More sources and discussion are in `reports/ARASTIRMA_RAPORU.md` (Turkish).
