"""Train the HRNet classifier on the preprocessed spectrograms.

uv run birdclf-train --config configs/hrnet.yaml
uv run birdclf-train --config configs/hrnet.yaml train.epochs=1    # quick smoke test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from birdclf.config import Config, load_config
from birdclf.data import SpectrogramDataset, class_balanced_sampler, load_meta
from birdclf.metrics import summarize
from birdclf.model import HRNetClassifier


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _worker_init(worker_id: int) -> None:
    np.random.seed((torch.initial_seed() + worker_id) % 2**32)


@torch.no_grad()
def predict_probs(model, loader, device, amp: bool) -> tuple[np.ndarray, np.ndarray]:
    """Average softmax over the crops of each clip. Batches are (B, crops, 1, mels, frames)."""
    model.eval()
    all_probs, all_labels = [], []
    for x, y in tqdm(loader, desc="eval", leave=False):
        b, n = x.shape[:2]
        x = x.flatten(0, 1).to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
        probs = logits.float().softmax(-1).view(b, n, -1).mean(1)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(y.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


@torch.no_grad()
def fp16_is_reliable(model: torch.nn.Module, x: torch.Tensor) -> bool:
    """Compare an fp16 autocast forward pass against fp32 on a real batch.

    Some GPU/cuDNN combinations (seen: GTX 1660 Ti + cuDNN 9.19) silently return NaNs from
    fp16 convolutions. One bad batch also poisons BatchNorm running statistics, so it is
    checked before training starts, in eval mode so running statistics are not touched.
    """
    was_training = model.training
    model.eval()
    ref = model(x).float()
    with torch.autocast(x.device.type, dtype=torch.float16):
        out = model(x).float()
    model.train(was_training)
    if not torch.isfinite(out).all():
        return False
    return bool((out - ref).abs().max() <= 0.05 * ref.abs().max() + 1e-3)


def build_model(cfg: Config, num_classes: int) -> HRNetClassifier:
    return HRNetClassifier(num_classes, cfg.model)


def train(cfg: Config) -> dict:
    seed_everything(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = cfg.train.amp and device.type == "cuda"
    torch.backends.cudnn.benchmark = True

    meta = load_meta(cfg.features_dir)
    classes = meta["classes"]
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.yaml")
    (run_dir / "classes.json").write_text(json.dumps(classes, indent=2))

    frames = cfg.audio.segment_frames
    train_ds = SpectrogramDataset(
        cfg.features_dir, "train", frames, train=True, spec_augment=cfg.train.spec_augment
    )
    val_ds = SpectrogramDataset(
        cfg.features_dir, "valid", frames, train=False, n_crops=cfg.train.eval_crops
    )
    sampler = class_balanced_sampler(train_ds.labels, cfg.train.sampling_power, cfg.train.seed)
    loader_kw = dict(
        num_workers=cfg.train.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=cfg.train.num_workers > 0,
        worker_init_fn=_worker_init,
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg.train.batch_size, sampler=sampler, drop_last=True, **loader_kw
    )
    val_loader = DataLoader(
        val_ds, batch_size=max(1, cfg.train.batch_size // cfg.train.eval_crops), **loader_kw
    )
    print(
        f"device={device} amp={amp} train={len(train_ds)} valid={len(val_ds)} "
        f"classes={len(classes)}"
    )

    model = build_model(cfg, len(classes)).to(device).to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"HRNet parameters: {n_params / 1e6:.2f} M")
    if amp:
        probe = next(iter(train_loader))[0].to(device).to(memory_format=torch.channels_last)
        if not fp16_is_reliable(model, probe):
            print(
                "WARNING: fp16 results on this GPU are wrong (NaN or far from fp32). "
                "Falling back to fp32 training."
            )
            amp = False

    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.train.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.train.lr,
    )
    steps_per_epoch = len(train_loader)
    if cfg.train.max_steps_per_epoch > 0:
        steps_per_epoch = min(steps_per_epoch, cfg.train.max_steps_per_epoch)
    total = cfg.train.epochs * steps_per_epoch
    warmup = cfg.train.warmup_epochs * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler(enabled=amp)

    log_path = run_dir / "history.csv"
    fields = [
        "epoch",
        "lr",
        "train_loss",
        "val_loss",
        "accuracy",
        "top5_accuracy",
        "macro_f1",
        "balanced_accuracy",
        "seconds",
    ]
    with open(log_path, "w", newline="") as fh:
        csv.writer(fh).writerow(fields)

    best, best_epoch = -1.0, -1
    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        t0 = time.time()
        running, seen = 0.0, 0
        bar = tqdm(train_loader, desc=f"epoch {epoch}/{cfg.train.epochs}", total=steps_per_epoch)
        for step, (x, y) in enumerate(bar):
            if step >= steps_per_epoch:
                break
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            target = F.one_hot(y, len(classes)).float()
            if cfg.train.mixup_alpha > 0:
                lam = float(np.random.beta(cfg.train.mixup_alpha, cfg.train.mixup_alpha))
                perm = torch.randperm(x.size(0), device=device)
                x = lam * x + (1 - lam) * x[perm]
                target = lam * target + (1 - lam) * target[perm]
            eps = cfg.train.label_smoothing
            target = target * (1 - eps) + eps / len(classes)

            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = torch.sum(-target * F.log_softmax(logits.float(), dim=-1), dim=-1).mean()

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running += loss.item() * x.size(0)
            seen += x.size(0)
            bar.set_postfix(loss=f"{running / seen:.3f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        probs, labels = predict_probs(model, val_loader, device, amp)
        val_loss = float(-np.log(probs[np.arange(len(labels)), labels] + 1e-9).mean())
        m = summarize(probs, labels)
        row = {
            "epoch": epoch,
            "lr": scheduler.get_last_lr()[0],
            "train_loss": running / seen,
            "val_loss": val_loss,
            **m,
            "seconds": round(time.time() - t0, 1),
        }
        with open(log_path, "a", newline="") as fh:
            csv.DictWriter(fh, fields).writerow(row)
        print(
            f"epoch {epoch}: train_loss={row['train_loss']:.3f} val_loss={val_loss:.3f} "
            f"acc={m['accuracy']:.3f} top5={m['top5_accuracy']:.3f} "
            f"macroF1={m['macro_f1']:.3f} ({row['seconds']}s)"
        )

        ckpt = {
            "model": model.state_dict(),
            "config": cfg.to_dict(),
            "classes": classes,
            "epoch": epoch,
            "metrics": m,
        }
        torch.save(ckpt, run_dir / "last.pt")
        if m["macro_f1"] > best:
            best, best_epoch = m["macro_f1"], epoch
            torch.save(ckpt, run_dir / "best.pt")
            print(f"  new best macro-F1 {best:.3f} -> {run_dir / 'best.pt'}")
        elif epoch - best_epoch >= cfg.train.patience:
            print(f"Early stopping: no improvement for {cfg.train.patience} epochs.")
            break

    summary = {"best_epoch": best_epoch, "best_macro_f1": best}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the bird HRNet")
    parser.add_argument("--config", default="configs/hrnet.yaml")
    parser.add_argument("overrides", nargs="*", help="section.key=value, e.g. train.epochs=5")
    args = parser.parse_args()
    print(train(load_config(args.config, args.overrides)))


if __name__ == "__main__":
    main()
