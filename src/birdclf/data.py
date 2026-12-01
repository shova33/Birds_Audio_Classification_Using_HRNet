"""PyTorch datasets that read crops from the packed spectrogram files made by preprocess.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from birdclf.audio import fit_length, standardize


def load_meta(features_dir: str | Path) -> dict:
    return json.loads((Path(features_dir) / "meta.json").read_text())


class SpectrogramDataset(Dataset):
    """Clips stored in features/<split>.f16 + features/<split>.csv.

    train=True  -> one random crop per clip, with SpecAugment masks.
    train=False -> `n_crops` evenly spaced crops per clip, shape (n_crops, 1, mels, frames).
    """

    def __init__(
        self,
        features_dir: str | Path,
        split: str,
        segment_frames: int,
        train: bool,
        n_crops: int = 1,
        spec_augment: bool = True,
    ):
        self.features_dir = Path(features_dir)
        self.split = split
        self.index = pd.read_csv(self.features_dir / f"{split}.csv")
        self.n_mels = load_meta(features_dir)["audio"]["n_mels"]
        self.segment_frames = segment_frames
        self.train = train
        self.n_crops = n_crops
        self.spec_augment = spec_augment and train
        self._data = None  # opened lazily so each DataLoader worker gets its own memmap

    @property
    def labels(self) -> np.ndarray:
        return self.index["label"].to_numpy()

    def __len__(self) -> int:
        return len(self.index)

    def _spec(self, i: int) -> np.ndarray:
        if self._data is None:
            self._data = np.memmap(self.features_dir / f"{self.split}.f16", np.float16, "r")
        row = self.index.iloc[i]
        size = self.n_mels * int(row.frames)
        flat = self._data[int(row.offset) : int(row.offset) + size]
        return np.asarray(flat, dtype=np.float32).reshape(self.n_mels, int(row.frames))

    def _augment(self, spec: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        spec = spec.copy()
        n_mels, frames = spec.shape
        for _ in range(2):  # two frequency masks
            w = rng.integers(0, n_mels // 8 + 1)
            f0 = rng.integers(0, n_mels - w + 1)
            spec[f0 : f0 + w, :] = 0.0
        for _ in range(2):  # two time masks
            w = rng.integers(0, frames // 10 + 1)
            t0 = rng.integers(0, frames - w + 1)
            spec[:, t0 : t0 + w] = 0.0
        return spec

    def __getitem__(self, i: int):
        spec = self._spec(i)
        label = int(self.index.label.iat[i])
        frames = self.segment_frames
        if self.train:
            rng = np.random.default_rng()
            start = int(rng.integers(0, max(spec.shape[1] - frames, 0) + 1))
            x = standardize(fit_length(spec, frames, start if spec.shape[1] >= frames else None))
            if self.spec_augment:
                x = self._augment(x, rng)
            return torch.from_numpy(x[None]), label
        t = spec.shape[1]
        if t <= frames or self.n_crops == 1:
            starts = [None]
        else:
            starts = np.linspace(0, t - frames, self.n_crops).astype(int).tolist()
        crops = [standardize(fit_length(spec, frames, s)) for s in starts]
        while len(crops) < self.n_crops:  # keep a fixed shape so batches stack
            crops.append(crops[0])
        return torch.from_numpy(np.stack(crops)[:, None]), label


def class_balanced_sampler(labels: np.ndarray, power: float, seed: int) -> WeightedRandomSampler:
    counts = np.bincount(labels)
    weights = counts[labels].astype(np.float64) ** -power
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        torch.from_numpy(weights), len(labels), replacement=True, generator=generator
    )
