"""AlphaDefect-style Asymmetric Actor-Critic PPO learner for Twilight Struggle.

Features:
  - Separate Macro vs Micro advantage standardization & separate entropy bonuses (AlphaDefect Eq. 6)
  - Asymmetric Critic trained with privileged opponent hands (Actor strictly public)
  - HL-Gauss categorical value loss + scalar MSE value loss
  - Auxiliary Opponent-Hand BCE prediction loss (on hidden cards only, teaching card-counting)
  - Muon (hidden 2D matrices) + AdamW (embeddings/heads/norms) hybrid optimizer
  - EMA weight averaging (decay 0.999)
  - Target-KL early stopping per epoch, gradient accumulation, grad-norm clipping, CUDA bf16 AMP
  - First-class PyTorch DDP multi-GPU support
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .ema import ModelEMA
from .env import RolloutBatch
from .features import SLOT_DECK_OR_HIDDEN, split_raw_obs
from .model import AlphaStruggleNet, hl_gauss_targets
from .muon import HybridMuonAdam


@dataclass
class PPOConfig:
    clip_eps: float = 0.2
    ppo_epochs: int = 2
    minibatch_size: int = 512
    grad_accum_steps: int = 1
    target_kl: float = 0.03
    value_loss_coef: float = 0.5
    hl_value_loss_coef: float = 0.25
    opp_hand_aux_coef: float = 0.25
    ent_coef_macro: float = 0.03
    ent_coef_micro: float = 0.01
    max_grad_norm: float = 1.0
    separate_adv_norm: bool = True
    adam_lr: float = 1.0e-4
    muon_lr: float = 1.5e-4
    use_muon: bool = True
    weight_decay: float = 0.0
    ema_decay: float = 0.999
    ema_warmup_steps: int = 50
    use_bf16: bool = True
    compile_model: bool = False


def _standardize_advantages(
    adv: torch.Tensor,
    is_macro: torch.Tensor,
    separate: bool,
) -> torch.Tensor:
    out = adv.clone()
    if not separate:
        return (out - out.mean()) / (out.std(unbiased=False) + 1e-8)

    for flag in (True, False):
        m = is_macro == flag
        if int(m.sum().item()) > 1:
            sub = out[m]
            out[m] = (sub - sub.mean()) / (sub.std(unbiased=False) + 1e-8)
    return out


class AsymmetricPPOLearner:
    """PPO trainer implementing the AlphaDefect optimization recipe with DDP support."""

    def __init__(
        self,
        model: AlphaStruggleNet,
        cfg: PPOConfig | None = None,
        device: torch.device | str = "cpu",
        ddp: bool = False,
        local_rank: int = 0,
    ):
        self.cfg = cfg or PPOConfig()
        self.device = torch.device(device)
        self.ddp = bool(ddp)
        self.raw_model = model.to(self.device)
        # Keep rollout inference eager (variable batch sizes 0..num_envs avoid Dynamo recompiles)
        self.infer_model: nn.Module = self.raw_model
        train_module: nn.Module = self.raw_model
        if self.cfg.compile_model and self.device.type == "cuda":
            train_module = torch.compile(self.raw_model, dynamic=True)

        if self.ddp:
            device_ids = [local_rank] if self.device.type == "cuda" else None
            self.model: nn.Module = nn.parallel.DistributedDataParallel(
                train_module,
                device_ids=device_ids,
                find_unused_parameters=False,
            )
        else:
            self.model = train_module

        self.optimizer = HybridMuonAdam(
            self.raw_model,
            adam_lr=self.cfg.adam_lr,
            muon_lr=self.cfg.muon_lr,
            use_muon=self.cfg.use_muon,
            weight_decay=self.cfg.weight_decay,
        )
        self.ema = ModelEMA(
            self.raw_model,
            decay=self.cfg.ema_decay,
            warmup_steps=self.cfg.ema_warmup_steps,
        )
        self.amp_dtype = (
            torch.bfloat16
            if (self.cfg.use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else None
        )
        self.update_count = 0
        self.total_decisions = 0

    def update(self, batch: RolloutBatch) -> dict[str, float]:
        """Run `ppo_epochs` of PPO over `batch` and update EMA weights."""
        self.model.train()
        N = batch.actions.shape[0]
        if N == 0:
            return {}

        # In DDP, every rank MUST execute the exact same number of minibatches/all-reduces
        # per epoch, otherwise ranks with differing collected lengths will deadlock on NCCL.
        N_sync = N
        if self.ddp and dist.is_initialized():
            n_t = torch.tensor([N], device=self.device, dtype=torch.int64)
            dist.all_reduce(n_t, op=dist.ReduceOp.MIN)
            N_sync = int(n_t.item())
            if N_sync == 0:
                return {}

        adv_norm = _standardize_advantages(
            batch.advantages,
            batch.is_macro,
            separate=self.cfg.separate_adv_norm,
        )

        # Explained variance of old value estimates before update
        ret_var = batch.returns.var(unbiased=False).item()
        if ret_var > 1e-8:
            explained_var = 1.0 - (batch.returns - batch.old_values).var(unbiased=False).item() / ret_var
        else:
            explained_var = 0.0

        use_amp = self.amp_dtype is not None and self.device.type == "cuda"
        mb_size = min(self.cfg.minibatch_size, N_sync)
        accum = max(1, int(self.cfg.grad_accum_steps))

        tot_pg = 0.0
        tot_vf = 0.0
        tot_hl = 0.0
        tot_aux = 0.0
        tot_ent = 0.0
        tot_kl = 0.0
        tot_clip = 0.0
        n_mbs = 0
        early_stopped = False

        for _epoch in range(self.cfg.ppo_epochs):
            perm = torch.randperm(N)[:N_sync]
            self.optimizer.zero_grad(set_to_none=True)
            epoch_kl_sum = 0.0
            epoch_mbs = 0

            n_chunks = (N_sync + mb_size - 1) // mb_size
            for step_idx in range(n_chunks):
                lo = step_idx * mb_size
                hi = min(N_sync, lo + mb_size)
                idx = perm[lo:hi]

                obs = batch.obs[idx].to(self.device, non_blocking=True)
                masks = batch.masks[idx].to(self.device, non_blocking=True)
                opp_hands = batch.opp_hands[idx].to(self.device, non_blocking=True)
                actions = batch.actions[idx].to(self.device, non_blocking=True)
                old_logps = batch.old_logps[idx].to(self.device, non_blocking=True)
                adv = adv_norm[idx].to(self.device, non_blocking=True)
                rets = batch.returns[idx].to(self.device, non_blocking=True)
                is_macro = batch.is_macro[idx].to(self.device, non_blocking=True)

                is_accum_boundary = ((step_idx + 1) % accum == 0) or (step_idx + 1 == n_chunks)
                # Suppress DDP all-reduce on intermediate accumulation steps
                sync_ctx = (
                    self.model.no_sync()
                    if (self.ddp and not is_accum_boundary and hasattr(self.model, "no_sync"))
                    else torch.enable_grad()
                )

                with sync_ctx:
                    with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=use_amp):
                        out = self.model(
                            obs,
                            action_mask=masks,
                            opp_true_hand=opp_hands if self.raw_model.cfg.use_privileged_critic else None,
                        )
                        logits = out["logits"].float()
                        log_probs_all = F.log_softmax(logits, dim=-1)
                        probs_all = log_probs_all.exp()
                        new_logps = log_probs_all.gather(1, actions.unsqueeze(-1)).squeeze(-1)

                        # Legal-action entropy (zero out masked entries safely)
                        legal_f = (masks > 0).float()
                        ent_per_step = -(probs_all * log_probs_all.clamp(min=-1e4) * legal_f).sum(dim=-1)
                        ent_weights = torch.where(
                            is_macro,
                            torch.full_like(ent_per_step, self.cfg.ent_coef_macro),
                            torch.full_like(ent_per_step, self.cfg.ent_coef_micro),
                        )
                        ent_bonus = (ent_weights * ent_per_step).mean()

                        log_ratio = (new_logps - old_logps).clamp(-20.0, 20.0)
                        ratio = log_ratio.exp()
                        surr1 = ratio * adv
                        surr2 = ratio.clamp(1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv
                        pg_loss = -torch.minimum(surr1, surr2).mean()

                        v_scalar = out["value_scalar"].float()
                        vf_loss = F.mse_loss(v_scalar, rets)

                        hl_loss = torch.zeros((), device=self.device)
                        if self.raw_model.cfg.use_hl_gauss and "value_hl_logits" in out:
                            hl_tgt = hl_gauss_targets(
                                rets,
                                self.raw_model.hl_edges.float(),
                                self.raw_model.hl_sigma,
                            )
                            hl_logp = F.log_softmax(out["value_hl_logits"].float(), dim=-1)
                            hl_loss = -(hl_tgt * hl_logp).sum(dim=-1).mean()

                        aux_loss = torch.zeros((), device=self.device)
                        if self.raw_model.cfg.use_opp_hand_aux and "opp_hand_logits" in out:
                            # Predict opponent hand only among cards in DECK_OR_HIDDEN (truly unseen)
                            _, cards_view, _ = split_raw_obs(obs)
                            hidden_mask = (cards_view[..., SLOT_DECK_OR_HIDDEN] > 0.5).float()
                            bce = F.binary_cross_entropy_with_logits(
                                out["opp_hand_logits"].float(),
                                opp_hands.float(),
                                reduction="none",
                            )
                            denom = hidden_mask.sum().clamp(min=1.0)
                            aux_loss = (bce * hidden_mask).sum() / denom

                        loss = (
                            pg_loss
                            + self.cfg.value_loss_coef * vf_loss
                            + self.cfg.hl_value_loss_coef * hl_loss
                            + self.cfg.opp_hand_aux_coef * aux_loss
                            - ent_bonus
                        )
                        scaled_loss = loss / accum

                    scaled_loss.backward()

                if is_accum_boundary:
                    if self.cfg.max_grad_norm > 0.0:
                        nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.cfg.max_grad_norm)
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > self.cfg.clip_eps).float().mean().item()

                tot_pg += pg_loss.item()
                tot_vf += vf_loss.item()
                tot_hl += hl_loss.item()
                tot_aux += aux_loss.item()
                tot_ent += ent_per_step.mean().item()
                tot_kl += approx_kl
                tot_clip += clip_frac
                epoch_kl_sum += approx_kl
                epoch_mbs += 1
                n_mbs += 1

            mean_epoch_kl = epoch_kl_sum / max(epoch_mbs, 1)
            if self.ddp and dist.is_initialized():
                kl_t = torch.tensor([mean_epoch_kl], device=self.device)
                dist.all_reduce(kl_t, op=dist.ReduceOp.AVG)
                mean_epoch_kl = float(kl_t.item())
            if self.cfg.target_kl > 0.0 and mean_epoch_kl > 1.5 * self.cfg.target_kl:
                early_stopped = True
                break

        self.update_count += 1
        world_size = dist.get_world_size() if (self.ddp and dist.is_initialized()) else 1
        self.total_decisions += N * world_size
        self.ema.update(self.raw_model)

        adam_lr, muon_lr = self.optimizer.get_lrs()
        denom = max(n_mbs, 1)
        return {
            "pg_loss": tot_pg / denom,
            "vf_loss": tot_vf / denom,
            "hl_loss": tot_hl / denom,
            "aux_loss": tot_aux / denom,
            "entropy": tot_ent / denom,
            "approx_kl": tot_kl / denom,
            "clip_frac": tot_clip / denom,
            "explained_var": float(explained_var),
            "early_stopped": float(early_stopped),
            "adam_lr": adam_lr,
            "muon_lr": muon_lr,
            "update": float(self.update_count),
            "total_decisions": float(self.total_decisions),
        }

    def save_checkpoint(self, path: str, extra: dict[str, Any] | None = None) -> None:
        payload = {
            "model_cfg": self.raw_model.cfg.__dict__,
            "ppo_cfg": self.cfg.__dict__,
            "model": self.raw_model.state_dict(),
            "ema": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "update_count": self.update_count,
            "total_decisions": self.total_decisions,
            "extra": extra or {},
        }
        torch.save(payload, path)

    def load_checkpoint(
        self,
        path: str,
        load_optimizer: bool = True,
        load_ema: bool = True,
        restore_counters: bool = True,
    ) -> dict[str, Any]:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.raw_model.load_state_dict(payload["model"], strict=True)
        if load_ema and "ema" in payload:
            self.ema.load_state_dict(payload["ema"])
        elif not load_ema:
            # Re-initialize EMA shadow cleanly from loaded weights (e.g. warm-start)
            self.ema = ModelEMA(
                self.raw_model,
                decay=self.cfg.ema_decay,
                warmup_steps=self.cfg.ema_warmup_steps,
            )
        if load_optimizer and "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        if restore_counters:
            self.update_count = int(payload.get("update_count", 0))
            self.total_decisions = int(payload.get("total_decisions", 0))
        return payload
