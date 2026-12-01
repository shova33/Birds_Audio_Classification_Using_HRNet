"""Measure training speed and GPU memory of model variants on random data.

uv run python scripts/benchmark_gpu.py
"""

import time

import torch
import torch.nn.functional as F

from birdclf.config import ModelConfig
from birdclf.model import HRNetClassifier

VARIANTS = {
    "w32 stem/2 (2024 layout) fp16": (ModelConfig(stem_stride=2), True),
    "w32 stem/4 fp16": (ModelConfig(stem_stride=4), True),
    "w32 stem/4 fp32": (ModelConfig(stem_stride=4), False),
    "w18 stem/4 fp32": (ModelConfig(widths=(18, 36, 72, 144), stem_stride=4), False),
}


def bench(
    cfg: ModelConfig, amp: bool, batch: int = 32, steps: int = 20, train_clips: int = 37000
) -> None:
    device = torch.device("cuda")
    model = HRNetClassifier(62, cfg).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    scaler = torch.amp.GradScaler(enabled=amp)
    x = torch.randn(batch, 1, 64, 512, device=device).to(memory_format=torch.channels_last)
    y = torch.randint(0, 62, (batch,), device=device)
    torch.cuda.reset_peak_memory_stats()
    for i in range(steps + 5):
        if i == 5:
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss = F.cross_entropy(model(x).float(), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    step = (time.time() - t0) / steps
    params = sum(p.numel() for p in model.parameters()) / 1e6
    mem = torch.cuda.max_memory_allocated() / 1e9
    epoch_min = step * train_clips / batch / 60
    print(
        f"{params:5.1f}M params | {step * 1000:6.0f} ms/step | {mem:4.2f} GB peak | "
        f"~{epoch_min:5.1f} min/epoch"
    )


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    print(torch.cuda.get_device_name())
    for name, (cfg, amp) in VARIANTS.items():
        print(f"{name:32s}", end=" ", flush=True)
        bench(cfg, amp)
        torch.cuda.empty_cache()
