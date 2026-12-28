"""AlphaDefect Muon + AdamW hybrid optimizer.

Directly follows AlphaDefect (arXiv:2611.31076v2, Section 2.3 & Appendix B.1) and
Jordan et al. (2024) / Liu et al. (2025, Moonlight):
  - Muon updates hidden 2D weight matrices (Transformer attention in_proj split into 3 Q/K/V
    blocks, out_proj, FFN weights, hidden linear layers of MLP heads) via Nesterov momentum
    (0.95) + 5-step Newton-Schulz orthogonalization + `0.2 * sqrt(max(m, n))` RMS scaling.
  - AdamW updates embeddings, small projections, output heads, biases, and LayerNorms.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import torch
import torch.nn as nn


def select_muon_params(
    net: nn.Module,
    min_dim: int = 64,
    exclude_glob_proj: bool = False,
) -> list[tuple[str, nn.Parameter, int]]:
    """Select hidden 2D weight matrices for Muon: `[(name, param, n_chunks)]`.

    Excludes:
      - Final linear layer of any `nn.Sequential` head or `_CandidateScorer.out`
      - Embeddings, LayerNorms, biases, 1D parameters, and projections with `min(shape) < min_dim`
      - When `exclude_glob_proj=True`, modules whose name ends with `glob_feat_proj` or
        `glob_extra_proj` (routing heterogeneous raw global input projections to AdamW)
    Splits `nn.MultiheadAttention.in_proj_weight` into 3 equal Q/K/V chunks along dim 0.
    """
    excluded_modules: set[str] = set()
    for mn, m in net.named_modules():
        if isinstance(m, nn.Sequential):
            lins = [f"{mn}.{cn}" if mn else cn for cn, c in m.named_children() if isinstance(c, nn.Linear)]
            if lins:
                excluded_modules.add(lins[-1])
        if hasattr(m, "out") and isinstance(getattr(m, "out"), nn.Linear):
            excluded_modules.add(f"{mn}.out" if mn else "out")
        if exclude_glob_proj and mn.endswith(("glob_feat_proj", "glob_extra_proj")):
            excluded_modules.add(mn)

    selected: list[tuple[str, nn.Parameter, int]] = []
    seen: set[int] = set()
    for mn, m in net.named_modules():
        if isinstance(m, nn.MultiheadAttention) and m.in_proj_weight is not None and m.in_proj_weight.requires_grad:
            pid = id(m.in_proj_weight)
            if pid not in seen:
                seen.add(pid)
                selected.append((f"{mn}.in_proj_weight", m.in_proj_weight, 3))
        elif (
            isinstance(m, nn.Linear)
            and mn not in excluded_modules
            and min(m.weight.shape) >= min_dim
            and m.weight.requires_grad
        ):
            pid = id(m.weight)
            if pid not in seen:
                seen.add(pid)
                selected.append((f"{mn}.weight", m.weight, 1))
    return selected


def newton_schulz_orthogonalize(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate `U @ V^T` for a batch of 2D matrices `(B, m, n)` using quintic Newton-Schulz."""
    a, b, c = 3.4445, -4.7750, 2.0315
    # Use bfloat16 on CUDA (fast Tensor Cores); float32 on CPU/MPS for numerical stability & compatibility
    work_dtype = torch.bfloat16 if g.device.type == "cuda" else torch.float32
    x = g.to(work_dtype)
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        s = x @ x.mT
        x = a * x + (b * s + c * (s @ s)) @ x
    return x.mT if tall else x


class Muon:
    """AlphaDefect Muon optimizer for hidden 2D weight matrices."""

    def __init__(
        self,
        items: list[tuple[str, nn.Parameter, int]],
        lr: float = 1.5e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        rms: float = 0.2,
        weight_decay: float = 0.0,
    ):
        self.items = items
        self.params = [p for _, p, _ in items]
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        self.rms = float(rms)
        self.weight_decay = float(weight_decay)
        self.buf: dict[str, torch.Tensor] = {
            name: torch.zeros_like(p, dtype=torch.float32) for name, p, _ in items
        }
        self.by_shape: dict[tuple[int, int], list[tuple[str, nn.Parameter, int]]] = defaultdict(list)
        for name, p, k in items:
            self.by_shape[(p.shape[0] // k, p.shape[1])].append((name, p, k))

    @torch.no_grad()
    def step(self) -> None:
        mu = self.momentum
        for (m, n), group in self.by_shape.items():
            active = [x for x in group if x[1].grad is not None]
            if not active:
                continue
            chunks = []
            has_grads: list[torch.Tensor] = []
            for name, p, k in active:
                g = torch.nan_to_num(p.grad.float(), nan=0.0, posinf=0.0, neginf=0.0)
                # Purely on-device zero-grad guard (zero host sync): skip momentum/weight updates
                # when a parameter's gradient is identically zero (e.g. `zero_touch` on single-side batch).
                has_grad = g.abs().amax() > 0
                has_grads.append(has_grad)
                buf = self.buf[name]
                new_buf = torch.where(has_grad, buf.lerp(g, 1.0 - mu), buf)
                buf.copy_(new_buf)
                u = g.lerp(buf, mu) if self.nesterov else buf
                chunks.append(u.view(k, m, n))
            orth = newton_schulz_orthogonalize(torch.cat(chunks, dim=0), steps=self.ns_steps)
            step_scale = -self.lr * self.rms * (max(m, n) ** 0.5)
            off = 0
            for (_name, p, k), has_grad in zip(active, has_grads):
                has_grad_f = has_grad.to(p.dtype)
                if self.weight_decay > 0.0:
                    p.mul_(1.0 - has_grad_f * (self.lr * self.weight_decay))
                update = orth[off : off + k].reshape(p.shape).to(p.dtype) * has_grad_f
                p.add_(update, alpha=step_scale)
                off += k

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)

    def state_dict(self) -> dict:
        return {
            "buf": {n: b.detach().cpu() for n, b in self.buf.items()},
            "lr": self.lr,
            "momentum": self.momentum,
        }

    def load_state_dict(self, sd: dict) -> None:
        self.lr = float(sd.get("lr", self.lr))
        self.momentum = float(sd.get("momentum", self.momentum))
        for n, b in (sd.get("buf") or {}).items():
            if n in self.buf and self.buf[n].shape == b.shape:
                self.buf[n].copy_(b.to(self.buf[n].device))


class HybridMuonAdam:
    """Convenience wrapper combining Muon (hidden 2D matrices) + Adam (rest), per AlphaDefect."""

    def __init__(
        self,
        net: nn.Module,
        adam_lr: float = 1.0e-4,
        muon_lr: float = 1.5e-4,
        use_muon: bool = True,
        adam_eps: float = 1e-5,
        weight_decay: float = 0.0,
        muon_momentum: float = 0.95,
        exclude_glob_proj: bool = False,
    ):
        self.use_muon = bool(use_muon)
        self.exclude_glob_proj = bool(exclude_glob_proj)
        muon_items = (
            select_muon_params(net, exclude_glob_proj=self.exclude_glob_proj)
            if self.use_muon
            else []
        )
        muon_ids = {id(p) for _, p, _ in muon_items}
        adam_params = [p for p in net.parameters() if p.requires_grad and id(p) not in muon_ids]

        self.muon = (
            Muon(
                muon_items,
                lr=muon_lr,
                momentum=muon_momentum,
                weight_decay=weight_decay,
            )
            if muon_items
            else None
        )
        use_fused = bool(adam_params) and all(p.is_cuda for p in adam_params)
        self.adam = torch.optim.AdamW(
            adam_params,
            lr=adam_lr,
            eps=adam_eps,
            weight_decay=weight_decay,
            fused=use_fused,
        )
        self.muon_param_count = sum(p.numel() for _, p, _ in muon_items)
        self.adam_param_count = sum(p.numel() for p in adam_params)

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        if self.muon is not None:
            self.muon.step()
        self.adam.step()

    def scale_lr(self, factor: float) -> tuple[float, float]:
        for g in self.adam.param_groups:
            g["lr"] *= factor
        adam_lr = float(self.adam.param_groups[0]["lr"])
        muon_lr = 0.0
        if self.muon is not None:
            self.muon.set_lr(self.muon.lr * factor)
            muon_lr = self.muon.lr
        return adam_lr, muon_lr

    def set_lrs(self, adam_lr: float, muon_lr: float) -> tuple[float, float]:
        for g in self.adam.param_groups:
            g["lr"] = float(adam_lr)
        out_adam = float(self.adam.param_groups[0]["lr"])
        out_muon = 0.0
        if self.muon is not None:
            self.muon.set_lr(float(muon_lr))
            out_muon = self.muon.lr
        return out_adam, out_muon

    def get_lrs(self) -> tuple[float, float]:
        adam_lr = float(self.adam.param_groups[0]["lr"])
        muon_lr = self.muon.lr if self.muon is not None else 0.0
        return adam_lr, muon_lr

    def state_dict(self) -> dict:
        return {
            "adam": self.adam.state_dict(),
            "muon": self.muon.state_dict() if self.muon is not None else None,
        }

    def load_state_dict(self, sd: dict) -> None:
        self.adam.load_state_dict(sd["adam"])
        if self.muon is not None and sd.get("muon") is not None:
            self.muon.load_state_dict(sd["muon"])
