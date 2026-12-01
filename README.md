# Bird Species Classification from Audio with HRNet

[![CI](https://github.com/shova33/Birds_Audio_Classification_Using_HRNet/actions/workflows/ci.yml/badge.svg)](https://github.com/shova33/Birds_Audio_Classification_Using_HRNet/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-ee4c2c)
![Task](https://img.shields.io/badge/task-audio%20classification-6f42c1)

An end-to-end deep learning pipeline that identifies **62 bird species of Nepal and South Asia** from
recordings of their calls. Audio is converted into log-mel spectrograms and classified by a
**High-Resolution Network (HRNet)** implemented from scratch in PyTorch.

| Top-1 accuracy | Top-5 accuracy | Macro-F1 | Species | Training recordings |
|:---:|:---:|:---:|:---:|:---:|
| **78.8%** | **91.1%** | **0.764** | 62 | 37,070 |

---

## Contents

1. [Highlights](#highlights)
2. [Tech stack](#tech-stack)
3. [Results](#results)
4. [Approach](#approach)
5. [Debugging and engineering findings](#debugging-and-engineering-findings)
6. [Getting started](#getting-started)
7. [Project structure](#project-structure)
8. [Limitations and future work](#limitations-and-future-work)
9. [Author and acknowledgements](#author-and-acknowledgements)

---

## Highlights

This project began as my 2024 university research project in TensorFlow/Keras. In 2026 I rebuilt it
end to end to apply what I had learned since. The main things it demonstrates:

- **Model implementation from a paper:** HRNet written from scratch in PyTorch (10.3 M parameters)
  and adapted from images to spectrograms.
- **Data quality and leakage detection:** a hash-based audit found 517 recordings filed under two
  different species and validation files copied from training. Both are removed automatically.
- **Training for imbalanced data:** class-balanced sampling, mixup, SpecAugment, label smoothing and
  early stopping on macro-F1, so rare species are not ignored.
- **Rigorous evaluation:** leakage-free validation, multi-crop testing, per-species metrics and a
  confusion-matrix error analysis.
- **Debugging at the numerical level:** traced NaN outputs to an fp16 cuDNN convolution on GTX 16-series
  GPUs and added an automatic safety check.
- **Performance engineering:** **~8.5× faster** epochs than the 2024 version (39 → 4.6 min) on the
  same 6 GB GPU.
- **Reproducible ML engineering:** config-driven experiments, seeded runs, unit tests, CI, a CLI and
  a Streamlit demo.

---

## Tech stack

| Area | Tools |
|---|---|
| Deep learning | PyTorch 2.11 (CUDA 12.8) |
| Audio processing | librosa, soundfile |
| Data and evaluation | NumPy (memory-mapped arrays), pandas, scikit-learn, matplotlib |
| Demo | Streamlit |
| Engineering | uv (dependencies and lockfile), pytest, ruff, GitHub Actions |
| Hardware | Single NVIDIA GTX 1660 Ti, 6 GB |

---

## Results

Evaluated on **3,398 validation recordings** across 62 species, with no file shared with training
(verified by hash). Each recording is scored on 3 crops and the predictions are averaged.

| Metric | Value |
|---|---|
| Top-1 accuracy | **78.8%** |
| Top-5 accuracy | **91.1%** |
| Macro-F1 | **0.764** |
| Balanced accuracy | **79.8%** |
| Model size | 10.3 M parameters |
| Training cost | 30 epochs × ~4.6 min on one GTX 1660 Ti |

The best checkpoint (epoch 28) was chosen by **macro-F1** rather than accuracy, because the classes
are highly imbalanced (1 to 166 validation recordings per species).

### Training curves

<p align="center">
  <img src="docs/figures/training_curves.png" width="90%" alt="Training and validation loss, top-1, top-5 accuracy and macro-F1 over 30 epochs">
</p>

- Validation metrics rise steadily and level off after about epoch 20, with **no sign of overfitting**.
- Training loss stays above validation loss. This is expected: mixup and label smoothing make the
  training objective harder and are not applied during validation.

### Error analysis

<p align="center">
  <img src="docs/figures/confusion_matrix.png" width="90%" alt="Row-normalised confusion matrix over 62 species">
</p>

Most species are recognised reliably. For example, Bar-headed Goose (F1 0.98), Rufous-vented Yuhina
(0.98) and Demoiselle Crane (0.96). The remaining errors follow clear patterns:

| Most frequent confusion | Likely cause |
|---|---|
| Black-breasted Weaver → Baya Weaver (F1 0.21) | Same genus (*Ploceus*), similar chattering calls; the rarer species is absorbed by the more common one |
| Gadwall → Mallard (Gadwall recall 0.39) | Closely related dabbling ducks with overlapping calls |
| Common Pochard → other ducks | Only 7 validation recordings; acoustically close to other wildfowl |
| House Crow ↔ Large-billed Crow | Two *Corvus* species with similar harsh calls |

**Takeaway:** most mistakes are between closely related species. This points to the limits of
short audio clips rather than a pipeline bug, and it shapes the [future work](#limitations-and-future-work).

---

## Approach

```
 mp3 / wav ──► 32 kHz mono ──► log-mel spectrogram ──► random 5.1 s crop ──► HRNet ──► 62 species
                               64 mels, 10 ms hop       + SpecAugment         4 parallel
                               stored once (fp16,       + mixup               resolutions
                               memory-mapped)           + balanced sampling
```

### 1. Data preparation ([preprocess.py](src/birdclf/preprocess.py))

- **Dataset:** about 40,500 recordings (37,070 train / 3,398 validation) from public sources
  (Kaggle, xeno-canto / eBird), screened manually in 2024.
- **Cleaning:** every file is hashed.
  - Files that appear under two different species are removed, because their true label is unknown.
  - Duplicates within one species are reduced to a single copy.
  - Validation is guaranteed to share no file with training.
  - Every exclusion is logged for review.
- **Features:** 64-band log-mel spectrograms (50 Hz to 14 kHz) are computed once and stored as
  float16 in one memory-mapped file. Training never decodes audio again, which removes the main
  data-loading bottleneck.

### 2. Model ([model.py](src/birdclf/model.py))

HRNet keeps a **full-resolution branch through the whole network** and runs lower-resolution
branches (1/2, 1/4, 1/8) in parallel, repeatedly exchanging information between them. This suits
bird audio:

- **High resolution** keeps fine time-frequency detail, such as short chirps and rapid trills.
- **Low resolution** captures longer patterns, such as song rhythm and repeated calls.

**Structure:** stride-4 convolutional stem → 3 stages with 2, 3 and 4 parallel branches (widths
32 / 64 / 128 / 256, residual blocks) → all branches upsampled and concatenated → global pooling →
dropout → linear classifier. Fusion layers resize to the exact target shape, so any input length works.

### 3. Training ([train.py](src/birdclf/train.py))

| Technique | Purpose |
|---|---|
| Random 5.1 s crops | A different view of every recording in each epoch |
| SpecAugment (time and frequency masking) | Robustness to background noise and missing frequency bands |
| Mixup (α = 0.4) | Regularisation; real recordings often contain overlapping sounds |
| Label smoothing (0.1) | Less overconfident, better-calibrated predictions |
| Square-root class-balanced sampling | Rare species seen more often, without heavy oversampling |
| AdamW, linear warmup, cosine learning-rate decay | Stable training from scratch |
| Early stopping on macro-F1 (patience 10) | Keeps the model that works best across *all* species |

### 4. Evaluation ([evaluate.py](src/birdclf/evaluate.py))

Multi-crop scoring, then top-1 and top-5 accuracy, macro-F1, balanced accuracy, a per-species
precision / recall / F1 report, a confusion matrix and training curves.

### 5. Inference and demo ([predict.py](src/birdclf/predict.py), [streamlit_app.py](app/streamlit_app.py))

Recordings of any length are scanned with overlapping 5-second windows and the predictions are
averaged. The Streamlit app lets you upload a recording and see its spectrogram and the top-5 species.

---

## Debugging and engineering findings

### Auditing the 2024 version

The 2024 Keras model reached 98.6% training accuracy but only **76% validation accuracy** after 47
epochs (about one week of training). Reviewing the code explained the gap:

| Problem found | Effect | Fix |
|---|---|---|
| Spectrograms cast to `int32` after normalisation | Values between about −3 and 3 collapsed to ~7 integers, destroying most information | Keep features as floating point |
| Duplicate files across species and across train/validation | Contradictory labels; validation score inflated by leakage | Hash-based deduplication |
| HRNet fusion failed when the input width was not divisible by 16 | Crashes or misaligned feature maps | Exact-size resizing in fusion layers |
| One fixed centre crop, no augmentation, no class balancing | Strong overfitting (98.6% train vs 76% validation) | Random crops, SpecAugment, mixup, balanced sampling |
| Full-resolution stem | ~39 min per epoch | Stride-4 stem: ~4.6 min per epoch |

The new **78.8% is measured on a clean validation set**, while the 2024 figure was measured on a set
that overlapped with training. The real improvement is therefore larger than the numbers alone show.

### Mixed precision produced NaNs on GTX 16-series GPUs

Mixed precision (fp16) is usually an easy speed-up, so I benchmarked it. On the GTX 1660 Ti it was
both **slower and numerically wrong**:

| GTX 1660 Ti, batch 32, 64×512 input | Time per step | Peak memory |
|---|---|---|
| fp16 (autocast) | 545 ms | 2.1 GB |
| **fp32** | **220 ms** | 4.5 GB |

- I isolated the problem to a single layer: with PyTorch 2.11 and cuDNN 9.19, an fp16 3×3 convolution
  (256 → 32 channels) returns **NaN for about 25% of its outputs**, although inputs and weights are
  finite. Disabling cuDNN gives correct results.
- One bad batch also writes NaN into the BatchNorm statistics, so the model stays broken even though
  the gradient scaler skips that update.
- **Solution:** training defaults to fp32. If fp16 is enabled (`train.amp=true`), the trainer first
  compares fp16 and fp32 outputs on a real batch and falls back to fp32 automatically if they differ.
  Reproduce with `uv run python scripts/benchmark_gpu.py`.

---

## Getting started

**Requirements:** Linux or WSL2, [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU with at least
6 GB for training.

```bash
git clone https://github.com/shova33/Birds_Audio_Classification_Using_HRNet.git
cd Birds_Audio_Classification_Using_HRNet
uv sync                                       # installs Python 3.12, PyTorch and all dependencies
```

| Step | Command | Output |
|---|---|---|
| 1. Preprocess (once) | `uv run birdclf-preprocess` | Clean, deduplicated log-mel features |
| 2. Train | `uv run birdclf-train` | `runs/hrnet/best.pt`, `last.pt`, `history.csv` |
| 3. Evaluate | `uv run birdclf-evaluate runs/hrnet/best.pt` | Metrics, per-species report, plots |
| 4. Predict | `uv run birdclf-predict runs/hrnet/best.pt recording.mp3` | Top species for one recording |
| 5. Demo | `uv run streamlit run app/streamlit_app.py` | Web app at http://localhost:8501 |

- **Configuration:** all hyperparameters are in [configs/hrnet.yaml](configs/hrnet.yaml) and can be
  overridden on the command line, e.g. `uv run birdclf-train train.epochs=5 train.batch_size=16`.
  Runs are seeded (`seed: 42`).
- **CPU only:** `uv sync --no-default-groups --group dev --group app --group cpu`.
- **Tests:** `uv run pytest`. The tests cover feature extraction, the model on different input
  lengths, configuration, deduplication and an end-to-end preprocessing run. They run in GitHub
  Actions with `ruff` linting on every push.

**Data:** the audio is not included because of its size and licensing. Any dataset with this layout
works (set `data_dir` in the config or the `DATA_DIR` environment variable):

```
data/
  train/<Species_Name>/audio/*.mp3
  valid/<Species_Name>/audio/*.mp3
```

---

## Project structure

```
src/birdclf/
  config.py        typed configuration (dataclasses ← YAML ← command-line overrides)
  audio.py         audio loading, log-mel features, cropping, normalisation
  preprocess.py    deduplication and feature extraction
  data.py          memory-mapped PyTorch datasets with random crops and SpecAugment
  model.py         HRNet classifier
  train.py         training loop, sampling, LR schedule, early stopping, fp16 check
  evaluate.py      metrics, per-species report, confusion matrix, training curves
  predict.py       sliding-window inference
app/               Streamlit demo
configs/           hyperparameters
scripts/           GPU benchmark and full training script
tests/             unit tests (run in CI)
docs/figures/      result plots used in this README
legacy/2024_keras/ original 2024 code, training log, project report and research paper
```

---

## Limitations and future work

| Limitation | Next step |
|---|---|
| Confusion between closely related species | Longer context windows, attention pooling over time, or hierarchical genus → species labels |
| Trained from scratch | Fine-tune pretrained audio models (BEATs, PANNs) or use BirdNET embeddings |
| Few recordings for some species | Few-shot learning or targeted data collection from xeno-canto |
| Mostly single-species, fairly clean recordings | Multi-label detection in long, noisy soundscapes, as in the BirdCLEF challenges |

---

## Author and acknowledgements

**Shova Gelal**: 2026 rebuild: data audit, PyTorch implementation, training pipeline, experiments,
evaluation and demo.

The original 2024 project was carried out by Shova Gelal, Bhawana Ojha and Baarosh Manandhar
(Department of Artificial Intelligence, Kathmandu University), supervised by Umesh Hengaju and
Dr. Yagya Raj Pandeya. The original report and research paper are in
[legacy/2024_keras](legacy/2024_keras).

**Reference:** J. Wang et al., *Deep High-Resolution Representation Learning for Visual Recognition*,
IEEE TPAMI, 2020.
