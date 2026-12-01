"""Evaluate a checkpoint on the validation split and write reports + figures.

    uv run birdclf-evaluate runs/hrnet/best.pt

Writes to <run_dir>/eval/: metrics.json, per_class.csv, confusion_matrix.png,
training_curves.png (from history.csv) and predictions.npz.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from birdclf.config import load_config  # noqa: E402
from birdclf.data import SpectrogramDataset  # noqa: E402
from birdclf.metrics import summarize  # noqa: E402
from birdclf.model import HRNetClassifier  # noqa: E402
from birdclf.train import predict_probs  # noqa: E402


def plot_confusion(cm: np.ndarray, classes: list[str], path: Path) -> None:
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(16, 14), dpi=120)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    names = [c.replace("_", " ") for c in classes]
    ax.set_xticks(range(len(classes)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), names, fontsize=7)
    ax.set_xlabel("Predicted species")
    ax.set_ylabel("True species")
    ax.set_title("Confusion matrix (row-normalised recall), validation set")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_history(history_csv: Path, path: Path) -> None:
    h = pd.read_csv(history_csv)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), dpi=120)
    a.plot(h.epoch, h.train_loss, label="train (mixup + smoothing)")
    a.plot(h.epoch, h.val_loss, label="validation")
    a.set_xlabel("epoch")
    a.set_ylabel("loss")
    a.legend()
    a.grid(alpha=0.3)
    for col, label in [
        ("accuracy", "top-1 accuracy"),
        ("top5_accuracy", "top-5 accuracy"),
        ("macro_f1", "macro F1"),
    ]:
        b.plot(h.epoch, h[col], label=label)
    b.set_xlabel("epoch")
    b.set_ylim(0, 1)
    b.legend()
    b.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint")
    parser.add_argument("checkpoint")
    parser.add_argument("--split", default="valid")
    parser.add_argument("--crops", type=int, default=None, help="crops per clip (default: config)")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    run_dir = ckpt_path.parent
    cfg = load_config(run_dir / "config.yaml")
    classes = ckpt["classes"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = cfg.train.amp and device.type == "cuda"  # fp16 is broken on some GPUs, see README

    model = HRNetClassifier(len(classes), cfg.model)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    crops = args.crops or cfg.train.eval_crops
    ds = SpectrogramDataset(
        cfg.features_dir, args.split, cfg.audio.segment_frames, train=False, n_crops=crops
    )
    loader = DataLoader(ds, batch_size=max(1, 32 // crops), num_workers=4)
    probs, labels = predict_probs(model, loader, device, amp)
    preds = probs.argmax(1)

    out = run_dir / "eval"
    out.mkdir(exist_ok=True)
    metrics = {
        **summarize(probs, labels),
        "clips": int(len(labels)),
        "epoch": ckpt["epoch"],
        "crops": crops,
        "split": args.split,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    report = classification_report(
        labels,
        preds,
        labels=range(len(classes)),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    per_class = pd.DataFrame(report).T.iloc[: len(classes)]
    per_class.index.name = "species"
    per_class.sort_values("f1-score").to_csv(out / "per_class.csv")
    plot_confusion(
        confusion_matrix(labels, preds, labels=range(len(classes))),
        classes,
        out / "confusion_matrix.png",
    )
    if (run_dir / "history.csv").exists():
        plot_history(run_dir / "history.csv", out / "training_curves.png")
    np.savez(out / "predictions.npz", probs=probs, labels=labels, paths=ds.index.path.values)
    print(json.dumps(metrics, indent=2))
    print("\nHardest species (lowest F1):")
    print(
        per_class.sort_values("f1-score")
        .head(10)[["precision", "recall", "f1-score", "support"]]
        .round(3)
    )


if __name__ == "__main__":
    main()
