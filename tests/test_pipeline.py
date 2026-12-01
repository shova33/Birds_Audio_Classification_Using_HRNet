"""Fast CPU tests: features, dataset crops, model shapes and a tiny end-to-end preprocess."""

import numpy as np
import pytest
import soundfile as sf
import torch

from birdclf.audio import fit_length, log_mel, standardize
from birdclf.config import AudioConfig, ModelConfig, load_config
from birdclf.data import SpectrogramDataset
from birdclf.model import HRNetClassifier

SMALL = ModelConfig(widths=(8, 16, 32, 64), blocks_per_branch=1, stem_channels=8)


def tone(seconds: float, freq: float, sr: int = 32000) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_log_mel_shape():
    cfg = AudioConfig()
    spec = log_mel(tone(5.0, 3000), cfg)
    assert spec.shape == (64, 501)  # 100 frames/s, centred STFT
    assert np.isfinite(spec).all()


@pytest.mark.parametrize("t", [100, 512, 2000])
def test_fit_length(t):
    spec = np.random.rand(64, t).astype(np.float32)
    assert fit_length(spec, 512).shape == (64, 512)


def test_standardize():
    x = standardize(np.random.rand(64, 512) * 50 - 80)
    assert abs(x.mean()) < 1e-5 and abs(x.std() - 1) < 1e-4


@pytest.mark.parametrize("frames", [501, 512, 300])
def test_hrnet_any_input_size(frames):
    model = HRNetClassifier(62, SMALL).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 1, 64, frames))
    assert out.shape == (2, 62)


def test_default_hrnet_builds():
    model = HRNetClassifier(62, ModelConfig())
    n = sum(p.numel() for p in model.parameters())
    assert 5e6 < n < 20e6


def test_config_overrides(tmp_path):
    cfg = load_config("configs/hrnet.yaml", ["train.epochs=3", "model.widths=[8,16,32,64]"])
    assert cfg.train.epochs == 3 and cfg.model.widths == (8, 16, 32, 64)
    with pytest.raises(KeyError):
        load_config(None, ["train.nope=1"])


def test_deduplicate(tmp_path):
    from birdclf.preprocess import deduplicate

    def put(rel, data):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    splits = {
        "train": [
            (put("train/A/x.mp3", b"shared"), "A"),
            (put("train/A/y.mp3", b"unique-a"), "A"),
            (put("train/A/y2.mp3", b"unique-a"), "A"),  # duplicate within species
            (put("train/B/x.mp3", b"shared"), "B"),  # same audio, other species
        ],
        "valid": [
            (put("valid/A/z.mp3", b"unique-a"), "A"),  # leak of a train file
            (put("valid/B/w.mp3", b"fine"), "B"),
        ],
    }
    kept, excluded = deduplicate(splits, workers=2)
    assert [p.name for p, _ in kept["train"]] == ["y.mp3"]
    assert [p.name for p, _ in kept["valid"]] == ["w.mp3"]
    assert len(excluded) == 4


def test_preprocess_and_dataset(tmp_path, monkeypatch):
    from birdclf import preprocess

    for split, n, shift in [("train", 3, 0), ("valid", 1, 100)]:
        for species, f in [("Bird_A", 2000), ("Bird_B", 5000)]:
            d = tmp_path / "data" / split / species / "audio"
            d.mkdir(parents=True)
            for i in range(n):
                sf.write(d / f"{species}{i}.wav", tone(2 + i * 4, f + shift), 32000)
    features = tmp_path / "features"
    monkeypatch.setattr(
        "sys.argv",
        [
            "x",
            "--config",
            "configs/hrnet.yaml",
            "--workers",
            "1",
            f"data_dir={tmp_path / 'data'}",
            f"features_dir={features}",
        ],
    )
    preprocess.main()

    train = SpectrogramDataset(features, "train", 512, train=True)
    assert len(train) == 6
    x, y = train[0]
    assert x.shape == (1, 64, 512) and y in (0, 1)
    valid = SpectrogramDataset(features, "valid", 512, train=False, n_crops=3)
    x, _ = valid[0]
    assert x.shape == (3, 1, 64, 512)
