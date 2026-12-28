"""Exponential Moving Average (EMA) weights for AlphaDefect-style noise reduction."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn as nn


class ModelEMA:
    """Maintains an exponential moving average of model parameters (decay = 0.999 in AlphaDefect)."""

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        warmup_steps: int = 0,
        smooth_warmup: bool = False,
    ):
        self.decay = float(decay)
        self.warmup_steps = int(warmup_steps)
        self.smooth_warmup = bool(smooth_warmup)
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().float().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        if self.smooth_warmup:
            eff_decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        elif self.warmup_steps > 0 and self.updates < self.warmup_steps:
            eff_decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        else:
            eff_decay = self.decay
        one_minus = 1.0 - eff_decay
        sd = model.state_dict()
        for k, s in self.shadow.items():
            if k in sd:
                s.mul_(eff_decay).add_(sd[k].detach().float(), alpha=one_minus)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        sd = model.state_dict()
        for k, s in self.shadow.items():
            if k in sd:
                sd[k].copy_(s.to(device=sd[k].device, dtype=sd[k].dtype))

    @contextmanager
    def apply_to(self, model: nn.Module) -> Iterator[nn.Module]:
        backup = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if k in self.shadow
        }
        self.copy_to(model)
        try:
            yield model
        finally:
            sd = model.state_dict()
            for k, v in backup.items():
                sd[k].copy_(v)

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "warmup_steps": self.warmup_steps,
            "smooth_warmup": self.smooth_warmup,
            "updates": self.updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.warmup_steps = int(state.get("warmup_steps", self.warmup_steps))
        self.smooth_warmup = bool(state.get("smooth_warmup", self.smooth_warmup))
        self.updates = int(state.get("updates", 0))
        for k, v in (state.get("shadow") or {}).items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(self.shadow[k].device))
