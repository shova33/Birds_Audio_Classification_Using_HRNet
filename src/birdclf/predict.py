"""Classify audio files with a trained checkpoint.

    uv run birdclf-predict runs/hrnet/best.pt some_recording.mp3 [more.wav ...]

Long recordings are cut into overlapping ~5 s windows; window probabilities are averaged.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from birdclf.audio import fit_length, load_audio, log_mel, standardize
from birdclf.config import AudioConfig, ModelConfig
from birdclf.model import HRNetClassifier


@dataclass
class Prediction:
    probs: np.ndarray  # (num_classes,)
    classes: list[str]
    window_probs: np.ndarray  # (windows, num_classes)

    def top(self, k: int = 5) -> list[tuple[str, float]]:
        idx = np.argsort(-self.probs)[:k]
        return [(self.classes[i], float(self.probs[i])) for i in idx]


class BirdClassifier:
    def __init__(self, checkpoint: str | Path, device: str | None = None):
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        self.audio_cfg = AudioConfig(**cfg["audio"])
        model_cfg = ModelConfig(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in cfg["model"].items()}
        )
        self.classes: list[str] = ckpt["classes"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = HRNetClassifier(len(self.classes), model_cfg)
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device).eval()

    def windows(self, spec: np.ndarray, hop_fraction: float = 0.5) -> np.ndarray:
        frames = self.audio_cfg.segment_frames
        t = spec.shape[1]
        if t <= frames:
            starts = [None]
        else:
            hop = max(1, int(frames * hop_fraction))
            starts = list(range(0, t - frames + 1, hop))
            if starts[-1] != t - frames:
                starts.append(t - frames)
        return np.stack([standardize(fit_length(spec, frames, s)) for s in starts])

    @torch.no_grad()
    def predict_audio(self, audio: np.ndarray, batch_size: int = 16) -> Prediction:
        spec = log_mel(audio, self.audio_cfg)
        x = torch.from_numpy(self.windows(spec)[:, None])
        out = []
        for i in range(0, len(x), batch_size):
            logits = self.model(x[i : i + batch_size].to(self.device))
            out.append(logits.float().softmax(-1).cpu().numpy())
        window_probs = np.concatenate(out)
        return Prediction(window_probs.mean(0), self.classes, window_probs)

    def predict_file(self, path: str | Path) -> Prediction:
        return self.predict_audio(load_audio(path, self.audio_cfg))


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict bird species for audio files")
    parser.add_argument("checkpoint")
    parser.add_argument("files", nargs="+")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    clf = BirdClassifier(args.checkpoint)
    for f in args.files:
        pred = clf.predict_file(f)
        print(f"\n{f}")
        for name, p in pred.top(args.top):
            print(f"  {p:6.1%}  {name.replace('_', ' ')}")


if __name__ == "__main__":
    main()
