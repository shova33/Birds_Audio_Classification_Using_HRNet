# Bird Species Classification from Audio with HRNet

[![CI](https://github.com/shova33/Birds_Audio_Classification_Using_HRNet/actions/workflows/ci.yml/badge.svg)](https://github.com/shova33/Birds_Audio_Classification_Using_HRNet/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-ee4c2c)

A deep learning system that identifies **62 bird species of Nepal and South Asia** from field
recordings of their calls. Recordings are converted into log-mel spectrograms and classified by a
**High-Resolution Network (HRNet)** implemented from scratch in PyTorch.

The project started as a university research project in 2024 (TensorFlow/Keras). In 2026 I rebuilt
it end to end: I audited the original pipeline, found and fixed data leakage and preprocessing bugs,
and redesigned training. The result is a reproducible pipeline that reaches **78.8% top-1 and 91.1%
top-5 accuracy** on a leakage-free validation set, and trains **~8.5× faster per epoch**.

📄 Project page: https://shova33.github.io/projects/bird-audio-classification.html

---

## Results

Validation set: 3,398 recordings, 62 species, no overlap with training data (verified by file hash).
Each clip is scored on 3 crops and the predictions are averaged.

| Metric | Value |
|---|---|
| Top-1 accuracy | **78.8%** |
| Top-5 accuracy | **91.1%** |
| Macro-F1 | **0.764** |
| Balanced accuracy | **79.8%** |
| Parameters | 10.3 M |
| Training time | 30 epochs × ~4.6 min on one 6 GB GTX 1660 Ti |

The best checkpoint (epoch 28) is selected by validation macro-F1 rather than accuracy, because the
classes are highly imbalanced (between 1 and 166 validation clips per species).

<p align="center">
  <img src="docs/figures/training_curves.png" width="90%" alt="Training and validation loss, top-1, top-5 accuracy and macro-F1 over 30 epochs">
</p>

Training loss stays above validation loss throughout. This is expected: mixup and label smoothing
are applied only during training, which makes the training objective harder. Validation metrics
plateau smoothly after epoch ~20 with no sign of overfitting.

### Error analysis

<p align="center">
  <img src="docs/figures/confusion_matrix.png" width="90%" alt="Row-normalised confusion matrix over 62 species">
</p>

Most species are recognised reliably: 58 species have at least 20 validation clips, and 7 of them
reach F1 ≥ 0.90 (e.g. Bar-headed Goose 0.98, Rufous-vented Yuhina 0.98, Demoiselle Crane 0.96).
The remaining errors are concentrated in a few clear patterns rather than spread randomly:

| Confusion | What it suggests |
|---|---|
| Black-breasted Weaver → Baya Weaver (F1 0.21) | Both are *Ploceus* weavers with similar chattering calls; the minority species is absorbed by the majority one |
| Gadwall → Mallard (Gadwall recall 0.39) | Closely related dabbling ducks (*Mareca* / *Anas*) with overlapping quacks |
| Common Pochard → other ducks | Only 7 validation clips; acoustically close to other wildfowl |
| House Crow ↔ Large-billed Crow | Two *Corvus* species with similar harsh calls |

So most remaining mistakes are between **closely related species**. This is a limit of short-clip
acoustic features, not a pipeline bug, and it points to the future work listed below.

---

## Pipeline

```
 mp3 / wav           log-mel                 training samples            model              output
───────────► 32 kHz mono ──► 64 × T spectrogram ──► random 5.1 s crop ──► HRNet ──► 62-way softmax
 (librosa)   (≤ 30 s)        50 Hz – 14 kHz          + SpecAugment         4 parallel    + sliding-window
                             hop 10 ms, fp16         + mixup               resolutions   inference
                             memory-mapped           + balanced sampling
```

### 1. Data preparation and cleaning ([preprocess.py](src/birdclf/preprocess.py))

- **Dataset:** ~40,500 recordings (37,070 train / 3,398 validation) from public sources (Kaggle,
  xeno-canto / eBird), screened manually in 2024.
- **Duplicate detection:** every file is hashed. Auditing the dataset this way showed that
  **517 identical recordings were filed under two unrelated species** (Black-crowned Night Heron and
  Eurasian Coot), and that some validation files were copies of training files. Cross-label duplicates are
  removed (their true label is unknown), within-class duplicates are collapsed, and validation is
  guaranteed to share no file with training. All exclusions are logged to
  `features/excluded_duplicates.csv`.
- **Features:** 64-band log-mel spectrograms (1024-point FFT, 10 ms hop) are computed once and stored
  as float16 in a single memory-mapped file. Training then never decodes audio again, which removes
  the main data-loading bottleneck.

### 2. Model: HRNet for spectrograms ([model.py](src/birdclf/model.py))

HRNet keeps a **high-resolution branch alive through the whole network** and adds lower-resolution
branches in parallel (1, 1/2, 1/4, 1/8), repeatedly exchanging information between them through
fusion layers. For bird audio this is useful because:

- fine time-frequency detail (short chirps, rapid trills) is kept at full resolution, and
- coarse, long-range structure (song rhythm, call repetition) is captured by the low-resolution branches.

Architecture: a stride-4 convolutional stem → 3 stages with 2, 3 and 4 parallel branches (widths
32/64/128/256, residual basic blocks) → all branches upsampled and concatenated → global pooling →
dropout → linear classifier. Fusion layers resize to the *exact* target shape, so the network accepts
any input length.

### 3. Training ([train.py](src/birdclf/train.py))

| Technique | Why |
|---|---|
| Random 5.1 s crops of each recording | Many different views of every clip in each epoch; acts as strong augmentation |
| **SpecAugment** (time and frequency masking) | Robustness to background noise and missing frequency bands |
| **Mixup** (α = 0.4) | Regularisation; field recordings often contain overlapping sounds anyway |
| **Label smoothing** (0.1) | Better-calibrated predictions, less overconfidence |
| **Square-root class-balanced sampling** | Rare species are seen more often without heavily oversampling them |
| AdamW + linear warmup + cosine LR decay | Stable optimisation from scratch |
| Early stopping on **macro-F1** | Selects the model that is good on *all* species, not only frequent ones |

### 4. Evaluation ([evaluate.py](src/birdclf/evaluate.py))

Multi-crop test-time evaluation, then top-1 / top-5 accuracy, macro-F1, balanced accuracy, a
per-species precision/recall/F1 report, a confusion matrix and training curves.

### 5. Inference ([predict.py](src/birdclf/predict.py), [app/](app/streamlit_app.py))

Recordings of any length are scanned with overlapping 5-second windows and the window predictions
are averaged. A Streamlit web app lets you upload a recording and see the top predictions with its
spectrogram.

---

## Research and engineering findings

### Auditing the 2024 pipeline

The 2024 Keras model reached 98.6% training accuracy but only **76% validation accuracy** after 47
epochs (about a week of training). Reviewing the code revealed why the results were unreliable:

| Problem found | Effect | Fix |
|---|---|---|
| Spectrograms cast to `int32` *after* normalisation | Values in roughly −3…3 collapsed to ~7 integers; most information destroyed | Keep features as float16/float32 |
| Duplicate files across species and across train/validation | Contradictory labels; validation score inflated by leakage | Hash-based deduplication |
| HRNet fusion failed when the width was not divisible by 16 | Crashes or silent misalignment | Exact-size resizing in fusion layers |
| One fixed centre crop per clip, no augmentation, no class balancing | Strong overfitting (98.6% train vs 76% validation) | Random crops, SpecAugment, mixup, balanced sampling |
| Full-resolution stem | ~39 min per epoch | Stride-4 stem: ~4.6 min per epoch |

The rebuilt model's 78.8% is measured on a **clean** validation set. The 2024 figure was measured on
a set that overlapped with training, so the real improvement is larger than the raw numbers show.

### Mixed precision gave wrong results on the GTX 16 series

Mixed precision (fp16) is normally a free speed-up, so I benchmarked it. On the GTX 1660 Ti it was
both slower and numerically wrong:

| GTX 1660 Ti, batch 32, 64×512 input | ms / step | peak memory |
|---|---|---|
| fp16 autocast | 545 | 2.1 GB |
| **fp32** | **220** | 4.5 GB |

I narrowed it down to a single layer: with PyTorch 2.11 and cuDNN 9.19, an fp16 3×3 convolution
(256 → 32 channels) returns **NaN for ~25% of outputs** even though inputs and weights are finite;
disabling cuDNN gives correct results. A single bad batch also writes NaN into BatchNorm running
statistics, so the model stays broken even though the gradient scaler skips that update.

Training therefore defaults to fp32. If `train.amp=true` is set, the trainer first compares fp16 and
fp32 outputs on a real batch and falls back to fp32 automatically if they disagree. Reproduce with
`uv run python scripts/benchmark_gpu.py`.

---

## Reproducing the results

Requirements: Linux or WSL2, [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU for training
(6 GB is enough).

```bash
git clone https://github.com/shova33/Birds_Audio_Classification_Using_HRNet.git
cd Birds_Audio_Classification_Using_HRNet
uv sync                                     # Python 3.12, PyTorch (CUDA 12.8), all dependencies

uv run birdclf-preprocess                   # dedupe + log-mel features (run once)
uv run birdclf-train                        # writes runs/hrnet/{best,last}.pt and history.csv
uv run birdclf-evaluate runs/hrnet/best.pt  # metrics, per-species report, confusion matrix, curves
uv run birdclf-predict runs/hrnet/best.pt recording.mp3

uv run streamlit run app/streamlit_app.py   # web demo at http://localhost:8501
```

All hyperparameters live in [configs/hrnet.yaml](configs/hrnet.yaml) and can be overridden from the
command line, e.g. `uv run birdclf-train train.epochs=5 train.batch_size=16`. Runs are seeded
(`seed: 42`). On a CPU-only machine, use
`uv sync --no-default-groups --group dev --group app --group cpu`.

**Data.** The audio is not included because of its size and licensing. Any dataset with this layout
works (set `data_dir` in the config or the `DATA_DIR` environment variable):

```
data/
  train/<Species_Name>/audio/*.mp3
  valid/<Species_Name>/audio/*.mp3
```

**Quality checks.** Unit tests cover feature extraction, cropping and normalisation, the model's
forward pass on arbitrary input lengths, config overrides, duplicate detection and an end-to-end
preprocess → dataset run. They run on CPU in GitHub Actions together with `ruff` linting on every
push.

---

## Repository structure

```
src/birdclf/
  config.py       typed configuration (dataclasses ← YAML ← command-line overrides)
  audio.py        audio loading, log-mel, cropping, normalisation (shared by training and app)
  preprocess.py   hash-based deduplication and feature extraction
  data.py         memory-mapped PyTorch datasets, random crops, SpecAugment
  model.py        HRNet classifier
  train.py        training loop: mixup, balanced sampling, LR schedule, early stopping, fp16 check
  evaluate.py     metrics, per-species report, confusion matrix, training curves
  predict.py      sliding-window inference
app/              Streamlit demo
configs/          hyperparameters
scripts/          GPU benchmark, full training script
tests/            CPU unit tests (run in CI)
docs/figures/     result plots used in this README
legacy/2024_keras/  original 2024 code, training log, reports and research paper (unchanged)
```

---

## Limitations and future work

- **Similar species:** most remaining errors are between related species (weavers, dabbling ducks,
  crows). Longer context windows, attention pooling over time, or hierarchical (genus → species)
  labels could help.
- **Pre-training:** the model is trained from scratch. Initialising from large audio models (e.g.
  BEATs, PANNs, or BirdNET embeddings) is a natural next experiment.
- **Rare species:** some species have very few recordings. Few-shot methods or targeted data collection
  from xeno-canto would improve them.
- **Field conditions:** recordings are mostly single-species and fairly clean. Detecting several
  species in long, noisy soundscapes (multi-label, as in the BirdCLEF challenges) is a harder and
  more realistic setting.

---

## Authors and acknowledgements

**Shova Gelal**: 2026 rebuild (data audit, PyTorch implementation, training pipeline, experiments,
evaluation and demo).

The original 2024 project was carried out by Shova Gelal, Bhawana Ojha and Baarosh Manandhar
(Department of Artificial Intelligence, Kathmandu University), supervised by Umesh Hengaju and
Dr. Yagya Raj Pandeya. The original report and research paper are in
[legacy/2024_keras](legacy/2024_keras).

HRNet: J. Wang et al., *Deep High-Resolution Representation Learning for Visual Recognition*,
IEEE TPAMI, 2020.
