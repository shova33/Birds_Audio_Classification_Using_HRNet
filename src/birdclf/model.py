"""HRNet classifier for spectrograms (PyTorch port of the 2024 Keras model in legacy/).

Structure (same as the 2024 version):
    stem (conv s2 + 4 bottlenecks)
    -> stage 2: 2 parallel branches  (full, 1/2 resolution)
    -> stage 3: 3 parallel branches  (+ 1/4)
    -> stage 4: 4 parallel branches  (+ 1/8)
    -> every branch upsampled to full resolution, concatenated
    -> global average pooling -> dropout -> linear classifier

Branches exchange information after every stage ("fuse"): lower resolutions are upsampled
with 1x1 conv + interpolation, higher ones downsampled with strided 3x3 convs. Interpolating
to the exact target size (instead of a fixed x2) makes any input size work.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from birdclf.config import ModelConfig


def conv_bn(c_in: int, c_out: int, k: int = 3, stride: int = 1, relu: bool = True) -> nn.Sequential:
    layers = [
        nn.Conv2d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False),
        nn.BatchNorm2d(c_out),
    ]
    if relu:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class BasicBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            conv_bn(channels, channels), conv_bn(channels, channels, relu=False)
        )

    def forward(self, x):
        return F.relu(self.body(x) + x)


class Bottleneck(nn.Module):
    def __init__(self, c_in: int, c_out: int, expansion: int = 4):
        super().__init__()
        mid = c_out // expansion
        self.body = nn.Sequential(
            conv_bn(c_in, mid, 1), conv_bn(mid, mid, 3), conv_bn(mid, c_out, 1, relu=False)
        )
        self.shortcut = nn.Identity() if c_in == c_out else conv_bn(c_in, c_out, 1, relu=False)

    def forward(self, x):
        return F.relu(self.body(x) + self.shortcut(x))


class Fuse(nn.Module):
    """Exchange information between all resolution branches."""

    def __init__(self, widths: list[int]):
        super().__init__()
        n = len(widths)
        self.paths = nn.ModuleList()
        for i in range(n):  # target branch
            row = nn.ModuleList()
            for j in range(n):  # source branch
                if j == i:
                    row.append(nn.Identity())
                elif j > i:  # lower resolution -> 1x1 conv, upsampled in forward()
                    row.append(conv_bn(widths[j], widths[i], 1, relu=False))
                else:  # higher resolution -> (i - j) strided convs
                    steps = []
                    for k in range(i - j):
                        last = k == i - j - 1
                        c_out = widths[i] if last else widths[j]
                        steps.append(conv_bn(widths[j], c_out, 3, stride=2, relu=not last))
                    row.append(nn.Sequential(*steps))
            self.paths.append(row)

    def forward(self, xs: list[torch.Tensor]) -> list[torch.Tensor]:
        out = []
        for i, row in enumerate(self.paths):
            size = xs[i].shape[-2:]
            total = xs[i]
            for j, path in enumerate(row):
                if j == i:
                    continue
                y = path(xs[j])
                if y.shape[-2:] != size:
                    y = F.interpolate(y, size=size, mode="nearest")
                total = total + y
            out.append(F.relu(total))
        return out


class Stage(nn.Module):
    """Parallel branches of BasicBlocks followed by a Fuse."""

    def __init__(self, widths: list[int], blocks: int):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(*[BasicBlock(w) for _ in range(blocks)]) for w in widths
        )
        self.fuse = Fuse(widths)

    def forward(self, xs):
        return self.fuse([branch(x) for branch, x in zip(self.branches, xs, strict=True)])


class Transition(nn.Module):
    """Adapt channels of existing branches and add one new branch at half resolution."""

    def __init__(self, widths_in: list[int], widths_out: list[int]):
        super().__init__()
        self.adapt = nn.ModuleList(
            conv_bn(c_in, c_out) for c_in, c_out in zip(widths_in, widths_out, strict=False)
        )
        self.new = conv_bn(widths_in[-1], widths_out[-1], stride=2)

    def forward(self, xs):
        out = [adapt(x) for adapt, x in zip(self.adapt, xs, strict=False)]
        return out + [self.new(xs[-1])]


class HRNetClassifier(nn.Module):
    def __init__(self, num_classes: int, cfg: ModelConfig | None = None, in_channels: int = 1):
        super().__init__()
        cfg = cfg or ModelConfig()
        w = list(cfg.widths)
        stem = [conv_bn(in_channels, cfg.stem_channels, 3, stride=2)]
        if cfg.stem_stride == 4:
            stem.append(conv_bn(cfg.stem_channels, cfg.stem_channels, 3, stride=2))
        elif cfg.stem_stride != 2:
            raise ValueError("stem_stride must be 2 or 4")
        stem_out = cfg.stem_channels * 4
        stem += [Bottleneck(cfg.stem_channels, stem_out)]
        stem += [Bottleneck(stem_out, stem_out) for _ in range(3)]
        self.stem = nn.Sequential(*stem)

        self.transitions = nn.ModuleList()
        self.stages = nn.ModuleList()
        prev = [stem_out]
        for n in range(2, len(w) + 1):
            self.transitions.append(Transition(prev, w[:n]))
            self.stages.append(Stage(w[:n], cfg.blocks_per_branch))
            prev = w[:n]

        self.dropout = nn.Dropout(cfg.dropout)
        self.classifier = nn.Linear(sum(w), num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Zero the last BN of each residual branch so blocks start as identity (stabler start).
        for m in self.modules():
            if isinstance(m, (BasicBlock, Bottleneck)):
                nn.init.zeros_(m.body[-1][1].weight)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        xs = [self.stem(x)]
        for transition, stage in zip(self.transitions, self.stages, strict=True):
            xs = stage(transition(xs))
        size = xs[0].shape[-2:]
        xs = [xs[0]] + [F.interpolate(t, size=size, mode="bilinear") for t in xs[1:]]
        return torch.cat(xs, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, 1, n_mels, frames) -> logits (batch, num_classes)."""
        h = self.features(x).mean(dim=(2, 3))
        return self.classifier(self.dropout(h))
