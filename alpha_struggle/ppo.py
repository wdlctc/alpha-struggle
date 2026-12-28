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

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .ema import ModelEMA
from .env import RolloutBatch
from .features import BASE_ACTION_SIZE, GLOBAL_SLICE, SLOT_DECK_OR_HIDDEN, split_raw_obs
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
    # Optional late-stage linear entropy annealing (disabled when end <= start or ent_min_scale >= 1.0)
    ent_anneal_start_update: int = 0
    ent_anneal_end_update: int = 0
    ent_min_scale: float = 1.0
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
    # BUG-15: Drop incomplete remainder chunks so every grad-accum group has exact size mb_size * accum
    drop_incomplete_accum_chunks: bool = False
    # BUG-16: 4-bucket (US/USSR x Macro/Micro) global-DDP advantage standardization when side_split=True
    per_side_adv_norm: bool = False
    # BUG-16: Independent US vs USSR tower gradient norm clipping when side_split=True
    per_side_grad_clip: bool = False
    # BUG-17: Update EMA at every optimizer step instead of once per PPO update
    ema_per_opt_step: bool = False
    # BUG-17: Forward smooth_warmup to ModelEMA (removes discontinuous warmup_steps cliff)
    ema_smooth_warmup: bool = False
    # Tier 1A: Optional per-side late-stage entropy floor (defaults to ent_min_scale when None)
    ent_min_scale_us: float | None = None
    ent_min_scale_ussr: float | None = None
    # Tier 1C: Exclude glob_feat_proj / glob_extra_proj from Muon (route raw global projections to AdamW)
    muon_exclude_glob_proj: bool = False
    # Tier 1F: Stop-grad distillation MSE weight for public critic head when use_public_critic_head=True
    pub_critic_distill_coef: float = 0.25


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


def _standardize_advantages_per_side(
    adv: torch.Tensor,
    is_macro: torch.Tensor,
    is_us: torch.Tensor,
    separate: bool,
    device: torch.device,
    ddp: bool,
) -> torch.Tensor:
    """Standardize advantages across global-DDP `(US/USSR x Macro/Micro)` buckets (BUG-16)."""
    out = adv.clone()
    stat_dtype = torch.float32 if device.type == "mps" else torch.float64
    if separate:
        masks = [
            is_us & is_macro,
            is_us & (~is_macro),
            (~is_us) & is_macro,
            (~is_us) & (~is_macro),
        ]
    else:
        masks = [is_us, ~is_us]

    stats = torch.zeros((len(masks), 3), device=device, dtype=stat_dtype)
    for bi, m in enumerate(masks):
        cnt = int(m.sum().item())
        if cnt > 0:
            sub = out[m].to(device=device, dtype=stat_dtype)
            stats[bi, 0] = sub.sum()
            stats[bi, 1] = (sub * sub).sum()
            stats[bi, 2] = float(cnt)

    if ddp and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    stats_cpu = stats.detach().cpu()
    for bi, m in enumerate(masks):
        cnt = float(stats_cpu[bi, 2].item())
        if cnt > 1.0:
            mean = float(stats_cpu[bi, 0].item()) / cnt
            var = max(0.0, float(stats_cpu[bi, 1].item()) / cnt - mean * mean)
            std = math.sqrt(var)
            out[m] = (out[m] - mean) / (std + 1e-8)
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
        # Keep rollout inference eager (variable batch sizes 0..num_envs avoid Dynamo recompiles).
        # Compile inner single-tower forward path(s) in-place (preserves state_dict keys & avoids
        # side_split torch.nonzero graph breaks while fusing all feature/encoder/head ops in train()).
        self.infer_model: nn.Module = self.raw_model
        if self.cfg.compile_model and self.device.type == "cuda":
            self.raw_model.enable_compile()

        if self.ddp:
            device_ids = [local_rank] if self.device.type == "cuda" else None
            self.model: nn.Module = nn.parallel.DistributedDataParallel(
                self.raw_model,
                device_ids=device_ids,
                find_unused_parameters=False,
            )
        else:
            self.model = self.raw_model

        self.optimizer = HybridMuonAdam(
            self.raw_model,
            adam_lr=self.cfg.adam_lr,
            muon_lr=self.cfg.muon_lr,
            use_muon=self.cfg.use_muon,
            weight_decay=self.cfg.weight_decay,
            exclude_glob_proj=self.cfg.muon_exclude_glob_proj,
        )
        self.ema = ModelEMA(
            self.raw_model,
            decay=self.cfg.ema_decay,
            warmup_steps=self.cfg.ema_warmup_steps,
            smooth_warmup=self.cfg.ema_smooth_warmup,
        )
        # Precompute disjoint US vs USSR parameter groups for independent side-split grad clipping (BUG-16)
        self._us_params: list[nn.Parameter] = []
        self._ussr_params: list[nn.Parameter] = []
        if self.raw_model.cfg.side_split and self.raw_model.ussr_net is not None:
            if getattr(self.raw_model, "_is_router", False) and self.raw_model.us_net is not None:
                self._us_params = list(self.raw_model.us_net.parameters())
            else:
                self._us_params = [
                    p for n, p in self.raw_model.named_parameters() if not n.startswith("ussr_net.")
                ]
            self._ussr_params = list(self.raw_model.ussr_net.parameters())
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

        if self.cfg.per_side_adv_norm and self.raw_model.cfg.side_split:
            is_us_all = batch.obs[:, GLOBAL_SLICE.start + 61] > 0.5
            adv_norm = _standardize_advantages_per_side(
                batch.advantages,
                batch.is_macro,
                is_us_all,
                separate=self.cfg.separate_adv_norm,
                device=self.device,
                ddp=self.ddp,
            )
        else:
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
        group_size = mb_size * accum
        if self.cfg.drop_incomplete_accum_chunks and N_sync >= group_size:
            N_eff = (N_sync // group_size) * group_size
        else:
            N_eff = N_sync

        # Pre-stage entire rank rollout batch to device ONCE (~300 MiB for 19k steps) so
        # multi-epoch minibatch indexing runs at HBM bandwidth instead of repeated pageable H2D copies.
        b_obs = batch.obs.to(self.device, non_blocking=True)
        b_masks = batch.masks.to(self.device, non_blocking=True)
        b_opp_hands = batch.opp_hands.to(self.device, non_blocking=True)
        b_actions = batch.actions.to(self.device, non_blocking=True)
        b_old_logps = batch.old_logps.to(self.device, non_blocking=True)
        b_adv = adv_norm.to(self.device, non_blocking=True)
        b_rets = batch.returns.to(self.device, non_blocking=True)
        b_is_macro = batch.is_macro.to(self.device, non_blocking=True)
        b_belief = (
            batch.card_belief.to(self.device, dtype=torch.float32, non_blocking=True)
            if batch.card_belief is not None
            else None
        )

        # Optional late-stage linear entropy coefficient annealing (with optional US vs USSR floors)
        min_scale_us = float(
            self.cfg.ent_min_scale if self.cfg.ent_min_scale_us is None else self.cfg.ent_min_scale_us
        )
        min_scale_ussr = float(
            self.cfg.ent_min_scale if self.cfg.ent_min_scale_ussr is None else self.cfg.ent_min_scale_ussr
        )
        ent_scale_us = 1.0
        ent_scale_ussr = 1.0
        if (
            self.cfg.ent_anneal_end_update > self.cfg.ent_anneal_start_update
            and self.update_count >= self.cfg.ent_anneal_start_update
        ):
            frac = min(
                1.0,
                float(self.update_count - self.cfg.ent_anneal_start_update)
                / float(self.cfg.ent_anneal_end_update - self.cfg.ent_anneal_start_update),
            )
            if min_scale_us < 1.0:
                ent_scale_us = 1.0 - frac * (1.0 - min_scale_us)
            if min_scale_ussr < 1.0:
                ent_scale_ussr = 1.0 - frac * (1.0 - min_scale_ussr)
        use_per_side_ent = abs(ent_scale_us - ent_scale_ussr) > 1e-12
        cur_ent_macro = self.cfg.ent_coef_macro * ent_scale_us
        cur_ent_micro = self.cfg.ent_coef_micro * ent_scale_us

        # Accumulate scalar metrics on device to eliminate per-minibatch .item() CUDA sync stalls
        tot_pg = torch.zeros((), device=self.device, dtype=torch.float32)
        tot_vf = torch.zeros((), device=self.device, dtype=torch.float32)
        tot_hl = torch.zeros((), device=self.device, dtype=torch.float32)
        tot_aux = torch.zeros((), device=self.device, dtype=torch.float32)
        tot_pub_vf = torch.zeros((), device=self.device, dtype=torch.float32)
        tot_ent = torch.zeros((), device=self.device, dtype=torch.float32)
        tot_kl = torch.zeros((), device=self.device, dtype=torch.float32)
        tot_clip = torch.zeros((), device=self.device, dtype=torch.float32)
        n_mbs = 0
        early_stopped = False

        for _epoch in range(self.cfg.ppo_epochs):
            perm = torch.randperm(N, device=self.device)[:N_eff]
            self.optimizer.zero_grad(set_to_none=True)
            epoch_kl_sum = torch.zeros((), device=self.device, dtype=torch.float32)
            epoch_mbs = 0

            n_chunks = (N_eff + mb_size - 1) // mb_size
            for step_idx in range(n_chunks):
                lo = step_idx * mb_size
                hi = min(N_eff, lo + mb_size)
                idx = perm[lo:hi]

                obs = b_obs.index_select(0, idx)
                masks = b_masks.index_select(0, idx)
                opp_hands = b_opp_hands.index_select(0, idx)
                actions = b_actions.index_select(0, idx)
                old_logps = b_old_logps.index_select(0, idx)
                adv = b_adv.index_select(0, idx)
                rets = b_rets.index_select(0, idx)
                is_macro = b_is_macro.index_select(0, idx)
                belief = b_belief.index_select(0, idx) if b_belief is not None else None

                group_start = (step_idx // accum) * accum
                group_end = min(n_chunks, group_start + accum)
                actual_accum = group_end - group_start
                is_accum_boundary = (step_idx + 1) == group_end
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
                            card_belief=belief,
                        )
                        logits = out["logits"].float()
                        log_probs_all = F.log_softmax(logits, dim=-1)
                        probs_all = log_probs_all.exp()
                        new_logps = log_probs_all.gather(1, actions.unsqueeze(-1)).squeeze(-1)

                        # Legal-action entropy (zero out masked entries safely)
                        legal_f = (masks[:, :BASE_ACTION_SIZE] > 0).float()
                        ent_per_step = -(probs_all * log_probs_all.clamp(min=-1e4) * legal_f).sum(dim=-1)
                        if use_per_side_ent:
                            obs_is_us = obs[:, GLOBAL_SLICE.start + 61] > 0.5
                            side_scale = torch.where(
                                obs_is_us,
                                torch.full_like(ent_per_step, ent_scale_us),
                                torch.full_like(ent_per_step, ent_scale_ussr),
                            )
                            base_ent_w = torch.where(
                                is_macro,
                                torch.full_like(ent_per_step, self.cfg.ent_coef_macro),
                                torch.full_like(ent_per_step, self.cfg.ent_coef_micro),
                            )
                            ent_weights = base_ent_w * side_scale
                        else:
                            ent_weights = torch.where(
                                is_macro,
                                torch.full_like(ent_per_step, cur_ent_macro),
                                torch.full_like(ent_per_step, cur_ent_micro),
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
                            denom_aux = hidden_mask.sum().clamp(min=1.0)
                            aux_loss = (bce * hidden_mask).sum() / denom_aux

                        pub_vf_loss = torch.zeros((), device=self.device)
                        if self.raw_model.cfg.use_public_critic_head and "value_public" in out:
                            if self.cfg.pub_critic_distill_coef > 0.0:
                                pub_vf_loss = F.mse_loss(
                                    out["value_public"].float(),
                                    out["value"].detach().float(),
                                )
                            elif self.ddp:
                                # Keep pub_value_* in DDP autograd graph when distill coef is explicitly 0
                                pub_vf_loss = out["value_public"].float().sum() * 0.0

                        loss = (
                            pg_loss
                            + self.cfg.value_loss_coef * vf_loss
                            + self.cfg.hl_value_loss_coef * hl_loss
                            + self.cfg.opp_hand_aux_coef * aux_loss
                            + self.cfg.pub_critic_distill_coef * pub_vf_loss
                            - ent_bonus
                        )
                        scaled_loss = loss / float(actual_accum)

                    scaled_loss.backward()

                if is_accum_boundary:
                    if self.cfg.max_grad_norm > 0.0:
                        if self.cfg.per_side_grad_clip and self.raw_model.cfg.side_split and self._ussr_params:
                            nn.utils.clip_grad_norm_(self._us_params, self.cfg.max_grad_norm)
                            nn.utils.clip_grad_norm_(self._ussr_params, self.cfg.max_grad_norm)
                        else:
                            nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.cfg.max_grad_norm)
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    if self.cfg.ema_per_opt_step:
                        self.ema.update(self.raw_model)

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > self.cfg.clip_eps).float().mean()
                    tot_pg.add_(pg_loss.detach())
                    tot_vf.add_(vf_loss.detach())
                    tot_hl.add_(hl_loss.detach())
                    tot_aux.add_(aux_loss.detach())
                    tot_pub_vf.add_(pub_vf_loss.detach())
                    tot_ent.add_(ent_per_step.detach().mean())
                    tot_kl.add_(approx_kl)
                    tot_clip.add_(clip_frac)
                    epoch_kl_sum.add_(approx_kl)
                epoch_mbs += 1
                n_mbs += 1

            mean_epoch_kl_t = epoch_kl_sum / max(epoch_mbs, 1)
            if self.ddp and dist.is_initialized():
                dist.all_reduce(mean_epoch_kl_t, op=dist.ReduceOp.AVG)
            mean_epoch_kl = float(mean_epoch_kl_t.item())
            if self.cfg.target_kl > 0.0 and mean_epoch_kl > 1.5 * self.cfg.target_kl:
                early_stopped = True
                break

        self.update_count += 1
        world_size = dist.get_world_size() if (self.ddp and dist.is_initialized()) else 1
        self.total_decisions += N_sync * world_size
        if not self.cfg.ema_per_opt_step:
            self.ema.update(self.raw_model)

        adam_lr, muon_lr = self.optimizer.get_lrs()
        denom = max(n_mbs, 1)
        stats_t = torch.stack([tot_pg, tot_vf, tot_hl, tot_aux, tot_pub_vf, tot_ent, tot_kl, tot_clip])
        max_rank_kl_t = tot_kl / float(denom)
        if self.ddp and dist.is_initialized():
            dist.all_reduce(stats_t, op=dist.ReduceOp.AVG)
            dist.all_reduce(max_rank_kl_t, op=dist.ReduceOp.MAX)
        stats_vec = stats_t.cpu().tolist()
        return {
            "pg_loss": stats_vec[0] / denom,
            "vf_loss": stats_vec[1] / denom,
            "hl_loss": stats_vec[2] / denom,
            "aux_loss": stats_vec[3] / denom,
            "pub_vf_loss": stats_vec[4] / denom,
            "entropy": stats_vec[5] / denom,
            "approx_kl": stats_vec[6] / denom,
            "max_rank_kl": float(max_rank_kl_t.item()),
            "clip_frac": stats_vec[7] / denom,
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
            "obs_features": int(self.raw_model.cfg.obs_features),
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
                smooth_warmup=self.cfg.ema_smooth_warmup,
            )
        if load_optimizer and "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        if restore_counters:
            self.update_count = int(payload.get("update_count", 0))
            self.total_decisions = int(payload.get("total_decisions", 0))
        return payload
