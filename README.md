# 🐦 Bird species classification from audio (HRNet)

[![CI](https://github.com/shova33/Birds_Audio_Classification_Using_HRNet/actions/workflows/ci.yml/badge.svg)](https://github.com/shova33/Birds_Audio_Classification_Using_HRNet/actions/workflows/ci.yml)

Identify **62 bird species** found in Nepal and South Asia from a recording of their call.
Audio is turned into a log-mel spectrogram, and a **High-Resolution Network (HRNet)** classifies it.

- 📄 Project page: https://shova33.github.io/projects/bird-audio-classification.html
- 🎧 Live demo: _see the project page_

<!-- RESULTS -->

## How it works

```
mp3/wav ──► 32 kHz mono ──► log-mel spectrogram ──► random 5.1 s crop ──► HRNet ──► 62 species
            (librosa)       64 mels, 100 frames/s    + SpecAugment, mixup     4 parallel resolutions
```

- **Features**: 64-band log-mel spectrogram (50 Hz to 14 kHz, 1024-pt FFT, hop 10 ms), computed once
  and stored in a single memory-mapped file, so training never decodes mp3s again.
- **Model**: HRNet. A stem, then 2, 3 and 4 parallel branches at full, 1/2, 1/4 and 1/8 resolution
  that keep exchanging information. All branches are upsampled, concatenated, globally pooled and
  passed to a linear classifier (~10 M parameters).
- **Training**: AdamW, warmup + cosine LR, label smoothing, mixup, SpecAugment, square-root
  class-balanced sampling, early stopping on validation macro-F1. About 4.5 min per epoch on a
  6 GB GTX 1660 Ti.
- **Evaluation**: every validation clip is scored on 3 crops (averaged). Reports top-1/top-5
  accuracy, macro-F1, balanced accuracy, a per-species report and a confusion matrix.

## Dataset

62 species and about 42,000 recordings collected from public sources (Kaggle, eBird / xeno-canto),
manually screened in 2024. Folder layout:

```
data/
  train/<Species_Name>/audio/*.mp3
  valid/<Species_Name>/audio/*.mp3
```

The audio is **not** in this repository because of its size and licensing. Use any dataset with this
layout (and set `data_dir` in `configs/hrnet.yaml` or the `DATA_DIR` environment variable).

**Data cleaning.** Preprocessing hashes every file and removes byte-identical duplicates:

- same file filed under two different species: all copies are dropped, since the label is unknown.
  In this dataset, 517 recordings appear in both *Black-crowned Night Heron* and *Eurasian Coot*.
- the same file twice within a species: one copy is kept.
- as a result, no validation clip is a copy of a training clip (no leakage).

The list of excluded files is written to `features/excluded_duplicates.csv`.

## Quick start

Requires Linux or WSL2, [uv](https://docs.astral.sh/uv/) and, for training, an NVIDIA GPU.

```bash
git clone https://github.com/shova33/Birds_Audio_Classification_Using_HRNet.git
cd Birds_Audio_Classification_Using_HRNet
uv sync                                    # Python 3.12 + PyTorch (CUDA 12.8) + dependencies

uv run birdclf-preprocess                  # audio -> features/ (one time)
uv run birdclf-train                       # trains, writes runs/hrnet/{best,last}.pt + history.csv
uv run birdclf-evaluate runs/hrnet/best.pt # metrics, per-class report, confusion matrix
uv run birdclf-predict runs/hrnet/best.pt my_recording.mp3

uv run streamlit run app/streamlit_app.py  # web demo at http://localhost:8501
```

Any setting can be overridden from the command line, e.g. `uv run birdclf-train train.epochs=5 train.batch_size=16`.
On a CPU-only machine use `uv sync --no-default-groups --group dev --group app --group cpu`.

## Repository layout

```
src/birdclf/
  config.py      all settings (dataclasses <- configs/hrnet.yaml <- CLI overrides)
  audio.py       loading, log-mel, cropping, normalisation (shared by training and the app)
  preprocess.py  dedupe + feature extraction into features/<split>.f16
  data.py        PyTorch datasets with random crops and SpecAugment
  model.py       HRNet classifier
  train.py       training loop (AMP, mixup, balanced sampling, early stopping)
  evaluate.py    metrics, per-class report, confusion matrix, training curves
  predict.py     sliding-window inference on any audio file
app/             Streamlit demo
tests/           fast CPU tests (run in GitHub Actions)
legacy/2024_keras/  the original 2024 TensorFlow/Keras code and training log, unchanged
```

## 2024 → 2026: what changed

This project began as a 2nd-semester B.Tech AI project at Kathmandu University (2024), built with
TensorFlow/Keras. The original code is kept unchanged in [`legacy/2024_keras`](legacy/2024_keras).
That model trained for 47 epochs (about a week) and peaked at **76% validation accuracy**
while reaching 98.6% training accuracy. The 2026 rebuild fixes the problems found on review:

| Issue in the 2024 code | Fix |
|---|---|
| Spectrograms were cast to `int32` after normalisation, collapsing values in roughly −3…3 to a few integers | Features kept as float16/float32 |
| HRNet fusion breaks for widths not divisible by 16 (501 frames) | Fusion resizes to the exact target size; input is 512 frames |
| Scripts were adapted from an earlier project (wrong class names, hard-coded `E:/` paths, `.wav` only, undefined `rhythm_net`) | One package with config, CLI and tests |
| Duplicate recordings across species and across train/valid | Hash-based dedupe during preprocessing |
| One fixed centre crop per clip, no augmentation, heavy class imbalance | Random crops, SpecAugment, mixup, balanced sampling, multi-crop evaluation |
| Full-resolution stem: about 39 min/epoch on a GTX 1660 Ti | Standard 2× stride-2 stem in fp32: about 4.5 min/epoch |

## A note on fp16 on GTX 16-series GPUs

Mixed precision (fp16) is usually the first speed-up to try, but on this GPU it was both **slower**
and **wrong**:

| GTX 1660 Ti, batch 32, 64×512 input | ms/step | peak memory |
|---|---|---|
| fp16 autocast | 545 | 2.1 GB |
| **fp32** | **220** | 4.5 GB |

With PyTorch 2.11 / cuDNN 9.19, an fp16 3×3 convolution with 256 input and 32 output channels returns
NaN for 25% of its outputs, even though inputs and weights are finite. Disabling cuDNN gives correct
results. A single bad batch also writes NaN into BatchNorm running statistics, so the model
stays broken even though the GradScaler skips the step. Training therefore defaults to fp32, and if
`train.amp=true` is set, `train.py` first compares fp16 with fp32 on a real batch and falls back to
fp32 when they disagree. Reproduce with `uv run python scripts/benchmark_gpu.py`.

## Acknowledgements

Original 2024 project by Shova Gelal, Bhawana Ojha and Baarosh Manandhar (Department of Artificial
Intelligence, Kathmandu University), supervised by Umesh Hengaju and Dr. Yagya Raj Pandeya.
HRNet: Wang et al., *Deep High-Resolution Representation Learning for Visual Recognition*, TPAMI 2020.
