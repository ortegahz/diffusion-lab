"""Tiny convolutional U-Net for local smoke tests.

torch is imported lazily inside the class; importing this module must not
import torch.  This round: syntax-check only, never run.
"""

from __future__ import annotations

__all__ = ["ToyUNet", "build_toy_unet"]


def _require_torch():
    import torch

    return torch


class ToyUNet:
    """Minimal time-conditioned conv module implemented in torch (lazy import)."""

    def __init__(self, in_channels: int = 3, out_channels: int = 3, base_channels: int = 16):
        torch = _require_torch()
        nn = torch.nn
        self._torch = torch
        self.conv1 = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.act = nn.SiLU()
        self.conv2 = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, base_channels),
            nn.SiLU(),
            nn.Linear(base_channels, base_channels),
        )

    def forward(self, x, t):
        torch = self._torch
        if not torch.is_tensor(t):
            t = torch.as_tensor(t, dtype=x.dtype, device=x.device)
        if t.ndim == 0:
            t = t.reshape(1)
        time_emb = self.time_mlp(t.reshape(-1, 1).to(dtype=x.dtype))[:, :, None, None]
        h = self.act(self.conv1(x)) + time_emb
        return self.conv2(h)

    def __call__(self, x, t):
        return self.forward(x, t)


def build_toy_unet(in_channels: int = 3, out_channels: int = 3, base_channels: int = 16):
    """Construct a ToyUNet (imports torch only when called)."""
    return ToyUNet(in_channels=in_channels, out_channels=out_channels, base_channels=base_channels)

