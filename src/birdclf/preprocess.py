"""Turn every audio clip into a log-mel spectrogram once, stored in one packed file per split.

Layout of features/<split>.f16: the spectrograms of all clips, one after another, each a
C-ordered (n_mels, frames) float16 block. features/<split>.csv says where each clip starts.
Training then reads random crops straight from this memory-mapped file.

    uv run birdclf-preprocess --config configs/hrnet.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from birdclf.audio import load_audio, log_mel
from birdclf.config import AudioConfig, load_config

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}


def list_clips(split_dir: Path) -> list[tuple[Path, str]]:
    """All audio files below split_dir/<species>/, labelled by the species folder name."""
    clips = []
    for species_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        for path in sorted(species_dir.rglob("*")):
            if path.suffix.lower() in AUDIO_EXTS:
                clips.append((path, species_dir.name))
    return clips


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def deduplicate(
    splits: dict[str, list[tuple[Path, str]]], workers: int
) -> tuple[dict[str, list[tuple[Path, str]]], pd.DataFrame]:
    """Remove byte-identical audio files that would corrupt training or evaluation.

    1. The same file under two different species: the label is unknown -> drop every copy.
    2. The same file twice within a species: keep one copy (the train copy if there is one).
    3. Consequently no validation file is an exact copy of a training file (no leakage).
    """
    rows = [(split, path, species) for split, clips in splits.items() for path, species in clips]
    with ThreadPoolExecutor(workers) as pool:
        hashes = list(tqdm(pool.map(_md5, [r[1] for r in rows]), total=len(rows), desc="hash"))
    df = pd.DataFrame(rows, columns=["split", "path", "species"]).assign(md5=hashes)
    order = {name: i for i, name in enumerate(splits)}  # train first
    df = df.sort_values(["split", "path"], key=lambda s: s.map(order) if s.name == "split" else s)

    conflict = df.groupby("md5").species.transform("nunique") > 1
    duplicate = ~conflict & df.duplicated("md5", keep="first")
    df["reason"] = ""
    df.loc[conflict, "reason"] = "same audio filed under several species"
    df.loc[duplicate, "reason"] = "exact duplicate of another file"

    kept = {
        split: [(Path(p), s) for p, s in zip(g.path, g.species, strict=True)]
        for split, g in df[df.reason == ""].groupby("split", sort=False)
    }
    return kept, df[df.reason != ""].drop(columns="md5")


def _features(path: Path, cfg: AudioConfig) -> tuple[Path, np.ndarray | None, str]:
    try:
        audio = load_audio(path, cfg)
        if len(audio) < cfg.sample_rate * 0.5 or audio.std() < 1e-4:
            return path, None, "too short or silent"
        return path, log_mel(audio, cfg).astype(np.float16), ""
    except Exception as exc:  # corrupt files should not stop a 40k-file run
        return path, None, f"{type(exc).__name__}: {exc}"


def build_split(split: str, clips, classes, cfg: AudioConfig, out_dir: Path, workers: int) -> None:
    bin_path = out_dir / f"{split}.f16"
    rows, skipped = [], []
    offset = 0
    labels = dict(clips)
    # Fresh ("spawn") worker processes that start with the one-thread limits set in main().
    # Without this, every worker also starts a thread per core for numpy/soxr, and on a
    # 16-thread CPU with 8 workers WSL becomes unresponsive.
    ctx = multiprocessing.get_context("spawn")
    with open(bin_path, "wb") as fh, ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        futures = [pool.submit(_features, path, cfg) for path, _ in clips]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=split):
            path, spec, err = fut.result()
            if spec is None:
                skipped.append({"path": str(path), "reason": err})
                continue
            fh.write(np.ascontiguousarray(spec).tobytes())
            species = labels[path]
            rows.append(
                {
                    "path": str(path),
                    "species": species,
                    "label": classes.index(species),
                    "offset": offset,
                    "frames": spec.shape[1],
                }
            )
            offset += spec.size
    columns = ["path", "species", "label", "offset", "frames"]
    pd.DataFrame(rows, columns=columns).to_csv(out_dir / f"{split}.csv", index=False)
    if skipped:
        pd.DataFrame(skipped).to_csv(out_dir / f"{split}_skipped.csv", index=False)
    print(f"{split}: {len(rows)} clips kept, {len(skipped)} skipped, {offset * 2 / 1e9:.2f} GB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/hrnet.yaml")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--splits", nargs="+", default=["train", "valid"])
    parser.add_argument("overrides", nargs="*", help="section.key=value")
    args = parser.parse_args()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(var, "1")  # inherited by the spawned workers

    cfg = load_config(args.config, args.overrides)
    out_dir = Path(cfg.features_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    classes = sorted(p.name for p in (cfg.data_path / "train").iterdir() if p.is_dir())
    meta = {"classes": classes, "audio": cfg.to_dict()["audio"]}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{len(classes)} species found in {cfg.data_path / 'train'}")

    splits = {}
    for split in args.splits:
        clips = list_clips(cfg.data_path / split)
        unknown = {s for _, s in clips} - set(classes)
        if unknown:
            raise SystemExit(f"{split} has species not in train: {sorted(unknown)}")
        splits[split] = clips

    splits, excluded = deduplicate(splits, args.workers)
    excluded.to_csv(out_dir / "excluded_duplicates.csv", index=False)
    print(f"Excluded {len(excluded)} files (see {out_dir / 'excluded_duplicates.csv'}):")
    print(excluded.groupby(["split", "reason"]).size().to_string())

    for split in args.splits:
        build_split(split, splits.get(split, []), classes, cfg.audio, out_dir, args.workers)


if __name__ == "__main__":
    main()
