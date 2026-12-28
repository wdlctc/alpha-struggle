"""AlphaDefect-style Entity-Record Transformer + Candidate Scorer + Asymmetric Critic for Twilight Struggle.

Architecture mirrors AlphaDefect (arXiv:2611.31076v2):
  1. Entity records:
     - 1 Global token (tracks, phase, decision context, active resolving card)
     - 6 Region summary tokens (control/domination/scoring status per region)
     - 84 Country tokens (learned country ID emb + static map content table + 26 board feats + 10 consequences)
     - 5 Card-zone pooled slots (DECK_OR_HIDDEN, DISCARD, REMOVED, ONGOING, KNOWN_OPP_HAND)
       using AlphaDefect's identity-binding residual MLP (`bind_pool`) + `log(1 + count) * pool_n`
     - Up to 32 salient Card tokens (MY_HAND, ACTIVE, PEEKED, KNOWN_OPP_HAND, ONGOING, and ALL legal card actions)
       each with learned card ID emb + static card content table + 14 dynamic card feats
  2. 6-layer pre-norm Transformer encoder (d=256, 4 heads, ff=1024, no positional encoding)
  3. Factored Candidate Scorer over all 220 base Twilight Struggle actions, mathematically identical
     to MLP([entity_A, entity_B, action_type_emb, global_repr]), with separate Macro vs Micro heads
  4. Asymmetric Actor-Critic:
     - Policy logits NEVER read privileged information (strictly public observation only)
     - Value heads (scalar + HL-Gauss categorical) read privileged opponent true hand during training
       (zeroed out at inference/search, plus optional privileged dropout during training)
     - Auxiliary Opponent-Hand Prediction head trained from public card/global representations
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .content_table import (
    NUM_CARDS,
    NUM_COUNTRIES,
    NUM_REGIONS,
    REGION_PRIMARY_SCORING_CARD_IDX,
    StaticContentTables,
    build_static_content_tables,
)
from .features import (
    ACT_BRANCH_OFFSET,
    ACT_CARD_OFFSET,
    ACT_CONFIRM_DONE,
    ACT_DEFCON_OFFSET,
    ACT_NODE_OFFSET,
    ACT_REGION_OFFSET,
    ACT_RESOLUTION_OFFSET,
    ACT_ROLL_DIE,
    AR_SLACK_GLOBAL_DIM,
    BASE_ACTION_SIZE,
    BOARD_FEAT_DIM,
    CARD_BELIEF_DIM,
    CARD_DEFCON_FEAT_DIM,
    CARD_EVENT_STATUS_DIM,
    CARD_FEAT_DIM,
    COUNTRY_CONSEQ_DIM,
    GLOBAL_FEAT_DIM,
    GLOBAL_SLICE,
    LAST_PLAY_COUNTRY_DIM,
    LAST_PLAY_GLOB_DIM,
    MAX_ATTENDED_CARDS,
    NUM_CARD_POOLS,
    OBS_FEAT_LAST_PLAY,
    OBS_FEAT_OPS_BUDGET,
    OBS_FEAT_OWN_KNOWN,
    OBS_FEAT_RELATIVE_EFFECTS,
    OPS_BUDGET_DIM,
    POOLED_CARD_SLOTS,
    REGION_FEAT_DIM,
    SLOT_ACTIVE_CARD,
    SLOT_DECK_OR_HIDDEN,
    SLOT_KNOWN_OPP_HAND,
    SLOT_MY_HAND,
    compute_ar_slack_globals,
    compute_card_defcon_features,
    compute_card_event_status,
    compute_country_consequences,
    compute_decision_is_macro,
    compute_privileged_scalars,
    compute_region_features,
    get_obs_width,
    select_attended_cards,
    split_obs_with_extras,
    split_raw_obs,
)

# Entity kind indices
KIND_GLOBAL = 0
KIND_REGION = 1
KIND_COUNTRY = 2
KIND_CARD_POOL = 3
KIND_CARD = 4
NUM_ENTITY_KINDS = 5

# Distinct candidate action-type buckets (for act_emb)
# 0: SELECT_CARD
# 1..5: RESOLUTION_0..4 (EVENT, SPACE, OPS_INFLUENCE, OPS_COUP, OPS_REALIGN)
# 6: ROLL_DIE
# 7: POINT_NODE (country)
# 8..15: BRANCH_0..7
# 16: CONFIRM_DONE
# 17..21: SET_DEFCON_1..5
# 22: SELECT_REGION
NUM_ACTION_TYPES = 23


def _build_action_type_indices() -> torch.Tensor:
    idx = torch.zeros(BASE_ACTION_SIZE, dtype=torch.long)
    idx[ACT_CARD_OFFSET : ACT_CARD_OFFSET + NUM_CARDS] = 0
    for k in range(5):
        idx[ACT_RESOLUTION_OFFSET + k] = 1 + k
    idx[ACT_ROLL_DIE] = 6
    idx[ACT_NODE_OFFSET : ACT_NODE_OFFSET + NUM_COUNTRIES] = 7
    for k in range(8):
        idx[ACT_BRANCH_OFFSET + k] = 8 + k
    idx[ACT_CONFIRM_DONE] = 16
    for k in range(5):
        idx[ACT_DEFCON_OFFSET + k] = 17 + k
    idx[ACT_REGION_OFFSET : ACT_REGION_OFFSET + NUM_REGIONS] = 22
    return idx


def _logit_mask_value(dtype: torch.dtype) -> float:
    """Return large negative logit mask safe for `dtype` (exact `-1e9` in fp32/bf16, finite in fp16)."""
    return max(-1e9, float(torch.finfo(dtype).min) * 0.5)


def hl_gauss_targets(
    returns: torch.Tensor,
    edges: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Compute HL-Gauss (Farebrother et al., 2024) soft bin targets `(B, K)` for scalar returns."""
    # CDF of N(y, sigma^2) evaluated at bin edges (tensor clamp avoids CUDA-CPU .item() syncs)
    y = returns.clamp(min=edges[0], max=edges[-1]).unsqueeze(-1)  # (B, 1)
    z = (edges.unsqueeze(0) - y) / (math.sqrt(2.0) * sigma)
    cdf = 0.5 * (1.0 + torch.erf(z))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp(min=0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)


@dataclass
class ModelConfig:
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    ff_mult: int = 4
    max_attended_cards: int = MAX_ATTENDED_CARDS
    separate_macro_micro: bool = True
    use_consequences: bool = True
    use_entity_identities: bool = True
    # Asymmetric critic + HL-Gauss categorical value head
    use_privileged_critic: bool = True
    priv_dropout: float = 0.1
    use_hl_gauss: bool = True
    hl_bins: int = 64
    hl_min: float = -1.5
    hl_max: float = 1.5
    hl_sigma_ratio: float = 0.75
    hl_detach_trunk: bool = False
    use_opp_hand_aux: bool = True
    # Optional AlphaDefect-style recycling (second encoder pass fed first-pass policy stats)
    recycle: bool = False
    # Dedicated US vs USSR parameter towers (E9-style side split: 2x specialized capacity, 1x FLOPs/decision)
    side_split: bool = False
    # Structured 4-dim DEFCON-suicide card features (v4)
    use_card_defcon_features: bool = False
    # Exact 4-dim card event prerequisite / cancellation / safe-for-Ops status features (v5)
    use_card_event_status: bool = False
    # Exact 4-dim public Bayesian reshuffle / era / held-card belief features (v7)
    use_card_belief: bool = False
    # Upgraded per-card factored opponent-hand prediction head reading [card_repr[c], glob_repr] (v7)
    use_per_card_opp_hand_head: bool = False
    # v8 feature version (1 = v1-v7 legacy bit-exact; >=2 = fixed 224-edge adjacency, fixed consequences/defcon/region/event/salience)
    feature_version: int = 1
    # DeepStruggle obs_features bitmask persisted in checkpoint metadata (BUG-23); unpacks OPS_BUDGET / LAST_PLAY when set
    obs_features: int = 0
    # Tier 1B: learned per-head pairwise graph-hop (0/1/2/3+) + same-region attention bias over 84 countries
    use_graph_attn_bias: bool = False
    # Tier 1C: explicit 6-dim public AR-slack & hand-budget globals (zero-init projection)
    use_ar_slack_globals: bool = False
    # Tier 1B: dedicated LayerNorm on unattended card_e before scattering when max_attended_cards < 110
    use_unattended_card_norm: bool = False
    # BUG-5 Dynamo fix: when side_split=True & use_tower_net=True, router owns symmetric us_net & ussr_net towers
    use_tower_net: bool = False
    # Tier 1F: lightweight public-only critic head distilled from privileged critic via stop-grad
    use_public_critic_head: bool = False
    # Tier 1F: lightweight second-pass refinement feeding calibrated hidden-card sigmoid(opp_hand_logits) back into card_e
    use_belief_recycling: bool = False


class _CandidateScorer(nn.Module):
    """Factored candidate scorer mathematically identical to MLP([ent_a, ent_b, act_emb, glob])."""

    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.proj_a = nn.Linear(d, hidden, bias=False)
        self.proj_b = nn.Linear(d, hidden, bias=False)
        self.proj_act = nn.Linear(d, hidden, bias=False)
        self.proj_g = nn.Linear(d, hidden, bias=True)
        self.out = nn.Linear(hidden, 1)

    def forward(
        self,
        card_repr: torch.Tensor,      # (B, 110, d)
        country_repr: torch.Tensor,   # (B, 84, d)
        region_repr: torch.Tensor,    # (B, 6, d)
        active_card: torch.Tensor,    # (B, d)
        glob: torch.Tensor,           # (B, d)
        none_ref: torch.Tensor,       # (d,)
        act_emb_table: torch.Tensor,  # (220, d)
        country_region: torch.Tensor, # (84,)
    ) -> torch.Tensor:
        B = glob.shape[0]
        h_g = self.proj_g(glob).unsqueeze(1)                    # (B, 1, H)
        h_act = self.proj_act(act_emb_table).unsqueeze(0)       # (1, 220, H)
        h_none_b = self.proj_b(none_ref).view(1, 1, -1)         # (1, 1, H)

        # Compute entity_A projections cleanly per entity group
        h_cards_a = self.proj_a(card_repr)                      # (B, 110, H)
        h_countries_a = self.proj_a(country_repr)               # (B, 84, H)
        h_regions_a = self.proj_a(region_repr)                  # (B, 6, H)
        h_active_a = self.proj_a(active_card).unsqueeze(1)      # (B, 1, H)
        h_glob_a = self.proj_a(glob).unsqueeze(1)               # (B, 1, H)

        # Entity_B for countries is their parent region; all other actions use none_ref
        h_regions_b = self.proj_b(region_repr)                  # (B, 6, H)
        h_countries_b = h_regions_b[:, country_region, :]       # (B, 84, H)

        # Assemble 220 candidate hidden activations in exact ActionEncoder slot order:
        # [0..109] cards (110)
        # [110..114] resolution (5)
        # [115] roll_die (1)
        # [116..199] countries (84)
        # [200..207] branch (8)
        # [208] confirm_done (1)
        # [209..213] defcon (5)
        # [214..219] regions (6)
        h_res_roll = h_active_a.expand(B, 6, -1) + h_none_b
        h_branch_done = h_active_a.expand(B, 9, -1) + h_none_b
        h_defcon = h_glob_a.expand(B, 5, -1) + h_none_b

        h_ab = torch.cat(
            [
                h_cards_a + h_none_b,
                h_res_roll,
                h_countries_a + h_countries_b,
                h_branch_done,
                h_defcon,
                h_regions_a + h_none_b,
            ],
            dim=1,
        )  # (B, 220, H)
        h = F.gelu(h_ab + h_act + h_g)
        return self.out(h).squeeze(-1)  # (B, 220)


class _PerCardOppHandHead(nn.Module):
    """Per-card opponent-hand predictor combining each card's encoded token with global context."""

    def __init__(self, d: int):
        super().__init__()
        self.proj_card = nn.Linear(d, d, bias=False)
        self.proj_glob = nn.Linear(d, d, bias=True)
        self.out = nn.Linear(d, 1)

    def forward(self, card_repr: torch.Tensor, glob_repr: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.proj_card(card_repr) + self.proj_glob(glob_repr).unsqueeze(1))
        return self.out(h).squeeze(-1)  # (B, 110)


class AlphaStruggleNet(nn.Module):
    """AlphaDefect-style Entity-Record Transformer for Twilight Struggle."""

    def __init__(
        self,
        cfg: ModelConfig | None = None,
        tables: StaticContentTables | None = None,
    ):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        tables = tables or build_static_content_tables(
            use_fixed_adjacency=(self.cfg.feature_version >= 2)
        )
        d = self.cfg.d_model

        # Optional torch.compile callable for _forward_single (set via enable_compile(); never in state_dict)
        self._compiled_forward_single = None

        # BUG-5 Dynamo fix: lightweight symmetric router owning identical us_net and ussr_net single-tower modules
        self._is_router = bool(self.cfg.side_split and self.cfg.use_tower_net)
        if self._is_router:
            single_cfg = replace(self.cfg, side_split=False, use_tower_net=False)
            self.us_net: AlphaStruggleNet | None = AlphaStruggleNet(single_cfg, tables=tables)
            self.ussr_net: AlphaStruggleNet | None = AlphaStruggleNet(single_cfg, tables=tables)
            # Clone US initial weights so step-0 US and USSR are identical functions
            self.ussr_net.load_state_dict(self.us_net.state_dict(), strict=True)
            if self.cfg.use_hl_gauss:
                self.register_buffer("hl_edges", self.us_net.hl_edges.clone(), persistent=False)
                self.register_buffer("hl_centers", self.us_net.hl_centers.clone(), persistent=False)
                self.hl_sigma = self.us_net.hl_sigma
            return

        self.us_net = None

        # Register static content buffers
        self.register_buffer("country_content", torch.from_numpy(tables.country_table), persistent=False)
        self.register_buffer("card_content", torch.from_numpy(tables.card_table), persistent=False)
        self.register_buffer("country_region", torch.from_numpy(tables.country_region), persistent=False)
        self.register_buffer("country_hop_dist", torch.from_numpy(tables.country_hop_dist), persistent=False)
        same_reg = (self.country_region.unsqueeze(0) == self.country_region.unsqueeze(1)).to(torch.float32)
        same_reg.fill_diagonal_(0.0)
        self.register_buffer("country_same_region", same_reg, persistent=False)
        self.register_buffer("card_ops", torch.from_numpy(tables.card_ops), persistent=False)
        self.register_buffer("card_is_scoring", torch.from_numpy(tables.card_is_scoring), persistent=False)
        self.register_buffer("card_side", torch.from_numpy(tables.card_side), persistent=False)
        self.register_buffer("card_defcon_static", torch.from_numpy(tables.card_defcon_static), persistent=False)
        self.register_buffer(
            "region_scoring_card_idx",
            torch.from_numpy(REGION_PRIMARY_SCORING_CARD_IDX.copy()),
            persistent=False,
        )
        not_china = torch.ones(NUM_CARDS, dtype=torch.bool)
        not_china[5] = False
        self.register_buffer("not_china_mask", not_china, persistent=False)

        # Region-to-country binary membership mask (6, 84)
        reg_mask = torch.zeros(NUM_REGIONS, NUM_COUNTRIES, dtype=torch.float32)
        for c_id, r_id in enumerate(tables.country_region.tolist()):
            reg_mask[r_id, c_id] = 1.0
        self.register_buffer("region_country_mask", reg_mask, persistent=False)
        self.register_buffer("action_type_idx", _build_action_type_indices(), persistent=False)

        c_country_dim = tables.country_table.shape[1]
        c_card_dim = tables.card_table.shape[1]

        # Entity identity embeddings + content projections + kind embeddings
        self.kind_emb = nn.Embedding(NUM_ENTITY_KINDS, d)
        self.country_id_emb = nn.Embedding(NUM_COUNTRIES, d)
        self.region_id_emb = nn.Embedding(NUM_REGIONS, d)
        self.card_id_emb = nn.Embedding(NUM_CARDS, d)

        self.country_content_proj = nn.Linear(c_country_dim, d, bias=False)
        self.card_content_proj = nn.Linear(c_card_dim, d, bias=False)

        # Dynamic feature projections
        self.board_feat_proj = nn.Linear(BOARD_FEAT_DIM, d)
        self.country_conseq_proj = nn.Linear(COUNTRY_CONSEQ_DIM, d, bias=False)
        self.region_feat_proj = nn.Linear(REGION_FEAT_DIM, d)
        self.card_feat_proj = nn.Linear(CARD_FEAT_DIM, d)
        self.glob_feat_proj = nn.Linear(GLOBAL_FEAT_DIM, d)

        # Optional v8 appended observation projections (OPS_BUDGET / LAST_PLAY)
        # Precompute static boolean flags so PyTorch 2.5 torch.compile(dynamic=True)
        # never wraps self.cfg.obs_features as a SymInt inside bitwise `&` operations.
        has_ops_budget = bool(self.cfg.obs_features & OBS_FEAT_OPS_BUDGET)
        has_last_play = bool(self.cfg.obs_features & OBS_FEAT_LAST_PLAY)
        self._has_ops_budget = has_ops_budget
        self._has_last_play = has_last_play
        self._has_extra_obs = has_ops_budget or has_last_play
        self._has_own_known = bool(self.cfg.obs_features & OBS_FEAT_OWN_KNOWN)
        self._has_relative_effects = bool(self.cfg.obs_features & OBS_FEAT_RELATIVE_EFFECTS)
        self._expected_obs_width = get_obs_width(self.cfg.obs_features)
        self._feature_version_ge2 = int(self.cfg.feature_version) >= 2
        self._static_all_cards = self._feature_version_ge2 and (int(self.cfg.max_attended_cards) >= NUM_CARDS)
        self._glob_extra_dim = (OPS_BUDGET_DIM if has_ops_budget else 0) + (
            LAST_PLAY_GLOB_DIM if has_last_play else 0
        )
        if self._glob_extra_dim > 0:
            self.glob_extra_proj = nn.Linear(self._glob_extra_dim, d, bias=False)
            nn.init.zeros_(self.glob_extra_proj.weight)
        if has_last_play:
            self.country_last_play_proj = nn.Linear(LAST_PLAY_COUNTRY_DIM, d, bias=False)
            nn.init.zeros_(self.country_last_play_proj.weight)

        # Optional v8 AR-slack & hand-budget globals (Tier 1C)
        if self.cfg.use_ar_slack_globals:
            self.ar_slack_proj = nn.Linear(AR_SLACK_GLOBAL_DIM, d, bias=False)
            nn.init.zeros_(self.ar_slack_proj.weight)

        if self.cfg.use_card_defcon_features:
            # Zero-initialized so warm-starting from v3 checkpoints is bit-exact function-preserving at step 0
            self.card_defcon_proj = nn.Linear(CARD_DEFCON_FEAT_DIM, d, bias=False)
            nn.init.zeros_(self.card_defcon_proj.weight)
        if self.cfg.use_card_event_status:
            self.card_event_status_proj = nn.Linear(CARD_EVENT_STATUS_DIM, d, bias=False)
            nn.init.zeros_(self.card_event_status_proj.weight)
        if self.cfg.use_card_belief:
            self.card_belief_proj = nn.Linear(CARD_BELIEF_DIM, d, bias=False)
            nn.init.zeros_(self.card_belief_proj.weight)

        # Optional Tier 1F neural belief recycling projection (zero-init)
        if self.cfg.use_belief_recycling:
            if not self.cfg.use_opp_hand_aux:
                raise ValueError("ModelConfig.use_belief_recycling=True requires use_opp_hand_aux=True")
            self.belief_recycle_proj = nn.Linear(1, d, bias=False)
            nn.init.zeros_(self.belief_recycle_proj.weight)

        # AlphaDefect-style identity-binding MLP before card-zone pooling (residual, zero-init out)
        self.bind_pool_in = nn.Linear(d, 2 * d)
        self.bind_pool_out = nn.Linear(2 * d, d)
        nn.init.zeros_(self.bind_pool_out.weight)
        nn.init.zeros_(self.bind_pool_out.bias)

        self.pool_emb = nn.Parameter(torch.zeros(NUM_CARD_POOLS, d))
        self.pool_n = nn.Parameter(torch.zeros(NUM_CARD_POOLS, d))

        # Pre-norm Transformer Encoder (AlphaDefect: 6 layers, d=256, 4 heads, ff=4*d, dropout=0)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=self.cfg.n_heads,
            dim_feedforward=self.cfg.ff_mult * d,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=self.cfg.n_layers,
            enable_nested_tensor=False,
        )
        self.out_norm = nn.LayerNorm(d)

        # Optional Tier 1B per-head country pairwise graph attention bias (zero-init)
        if self.cfg.use_graph_attn_bias:
            self.graph_hop_bias = nn.Embedding(4, self.cfg.n_heads)
            nn.init.zeros_(self.graph_hop_bias.weight)
            self.graph_same_region_bias = nn.Parameter(torch.zeros(self.cfg.n_heads))

        # Optional Tier 1B dedicated LayerNorm for unattended card_e when max_attended_cards < 110
        if self.cfg.use_unattended_card_norm and self.cfg.max_attended_cards < NUM_CARDS:
            self.unattended_card_norm: nn.LayerNorm | None = nn.LayerNorm(d)
        else:
            self.unattended_card_norm = None

        # Optional AlphaDefect-style recycling projection (zero-init)
        if self.cfg.recycle:
            self.rcy_card_proj = nn.Linear(2, d, bias=False)
            self.rcy_country_proj = nn.Linear(2, d, bias=False)
            self.rcy_glob_proj = nn.Linear(3, d, bias=False)
            for m in (self.rcy_card_proj, self.rcy_country_proj, self.rcy_glob_proj):
                nn.init.zeros_(m.weight)

        # Candidate scoring heads (separate Macro vs Micro, exact AlphaDefect dual-head design)
        self.act_type_emb = nn.Embedding(NUM_ACTION_TYPES, d)
        self.none_ref = nn.Parameter(torch.zeros(d))
        self.cand_macro = _CandidateScorer(d, 2 * d)
        if self.cfg.separate_macro_micro:
            self.cand_micro = _CandidateScorer(d, 2 * d)
        else:
            self.cand_micro = self.cand_macro

        # Privileged Critic-ONLY opponent hand encoder (NEVER touches policy)
        if self.cfg.use_privileged_critic:
            self.priv_card_emb = nn.Embedding(NUM_CARDS, d)
            self.priv_content_proj = nn.Linear(c_card_dim, d, bias=False)
            if self.cfg.use_card_defcon_features:
                self.priv_defcon_proj = nn.Linear(CARD_DEFCON_FEAT_DIM, d, bias=False)
                nn.init.zeros_(self.priv_defcon_proj.weight)
            if self.cfg.use_card_event_status:
                self.priv_event_status_proj = nn.Linear(CARD_EVENT_STATUS_DIM, d, bias=False)
                nn.init.zeros_(self.priv_event_status_proj.weight)
            if self.cfg.use_card_belief:
                self.priv_belief_proj = nn.Linear(CARD_BELIEF_DIM, d, bias=False)
                nn.init.zeros_(self.priv_belief_proj.weight)
            self.priv_scalar_proj = nn.Linear(14, d)
            self.priv_fuse = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
            nn.init.zeros_(self.priv_fuse[2].weight)
            nn.init.zeros_(self.priv_fuse[2].bias)

        # Value heads (Macro & Micro scalar + optional HL-Gauss categorical)
        val_in = 2 * d if self.cfg.use_privileged_critic else d
        self.value_macro = nn.Sequential(nn.Linear(val_in, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))
        if self.cfg.separate_macro_micro:
            self.value_micro = nn.Sequential(nn.Linear(val_in, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))
        else:
            self.value_micro = self.value_macro

        # Optional Tier 1F public-only critic head (distilled via stop-grad from privileged value)
        if self.cfg.use_public_critic_head:
            self.pub_value_macro = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
            if self.cfg.separate_macro_micro:
                self.pub_value_micro = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
            else:
                self.pub_value_micro = self.pub_value_macro

        if self.cfg.use_hl_gauss:
            K = self.cfg.hl_bins
            self.value_hl_macro = nn.Sequential(nn.Linear(val_in, 2 * d), nn.GELU(), nn.Linear(2 * d, K))
            if self.cfg.separate_macro_micro:
                self.value_hl_micro = nn.Sequential(nn.Linear(val_in, 2 * d), nn.GELU(), nn.Linear(2 * d, K))
            else:
                self.value_hl_micro = self.value_hl_macro
            edges = torch.linspace(self.cfg.hl_min, self.cfg.hl_max, K + 1)
            self.register_buffer("hl_edges", edges, persistent=False)
            self.register_buffer("hl_centers", 0.5 * (edges[:-1] + edges[1:]), persistent=False)
            self.hl_sigma = float((self.cfg.hl_max - self.cfg.hl_min) / K * self.cfg.hl_sigma_ratio)

        # Auxiliary Opponent-Hand Prediction head (from PUBLIC representations only)
        if self.cfg.use_opp_hand_aux:
            if self.cfg.use_per_card_opp_hand_head:
                self.opp_hand_head: nn.Module = _PerCardOppHandHead(d)
            else:
                self.opp_hand_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, NUM_CARDS))

        # Legacy side_split mode (`use_tower_net=False`): `self` handles US rows, `self.ussr_net` handles USSR rows
        if self.cfg.side_split:
            ussr_cfg = replace(self.cfg, side_split=False, use_tower_net=False)
            self.ussr_net = AlphaStruggleNet(ussr_cfg, tables=tables)
            # Clone US initial weights so step-0 US and USSR are identical functions
            us_sd = {k: v for k, v in self.state_dict().items() if not k.startswith("ussr_net.")}
            self.ussr_net.load_state_dict(us_sd, strict=True)
        else:
            self.ussr_net = None

    def enable_compile(self) -> None:
        """Compile single-tower forward path(s) for training without altering state_dict keys.

        Keeps rollout/eval inference eager (variable small batch sizes avoid guard overhead),
        while fusing feature-engineering, Transformer, candidate scorer, and head ops in train().
        """
        import torch._dynamo as dynamo

        dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 64)
        if self._is_router:
            assert self.us_net is not None and self.ussr_net is not None
            self.us_net._compiled_forward_single = torch.compile(
                self.us_net._forward_single, dynamic=True
            )
            self.ussr_net._compiled_forward_single = torch.compile(
                self.ussr_net._forward_single, dynamic=True
            )
            return
        self._compiled_forward_single = torch.compile(self._forward_single, dynamic=True)
        if self.ussr_net is not None:
            self.ussr_net._compiled_forward_single = torch.compile(
                self.ussr_net._forward_single, dynamic=True
            )

    def _is_optional_warm_start_key(self, key: str) -> bool:
        suffixes: list[str] = []
        if self.cfg.use_card_defcon_features:
            suffixes.extend(("card_defcon_proj.weight", "priv_defcon_proj.weight"))
        if self.cfg.use_card_event_status:
            suffixes.extend(("card_event_status_proj.weight", "priv_event_status_proj.weight"))
        if self.cfg.use_card_belief:
            suffixes.extend(("card_belief_proj.weight", "priv_belief_proj.weight"))
        if self.cfg.obs_features & (OBS_FEAT_OPS_BUDGET | OBS_FEAT_LAST_PLAY):
            suffixes.append("glob_extra_proj.weight")
        if self.cfg.obs_features & OBS_FEAT_LAST_PLAY:
            suffixes.append("country_last_play_proj.weight")
        if self.cfg.use_ar_slack_globals:
            suffixes.append("ar_slack_proj.weight")
        if self.cfg.use_graph_attn_bias:
            suffixes.extend(("graph_hop_bias.weight", "graph_same_region_bias"))
        if self.cfg.use_unattended_card_norm and self.cfg.max_attended_cards < NUM_CARDS:
            suffixes.extend(("unattended_card_norm.weight", "unattended_card_norm.bias"))
        if self.cfg.use_belief_recycling:
            suffixes.append("belief_recycle_proj.weight")
        if self.cfg.use_public_critic_head:
            suffixes.extend((
                "pub_value_macro.0.weight",
                "pub_value_macro.0.bias",
                "pub_value_macro.2.weight",
                "pub_value_macro.2.bias",
                "pub_value_micro.0.weight",
                "pub_value_micro.0.bias",
                "pub_value_micro.2.weight",
                "pub_value_micro.2.bias",
            ))
        if not suffixes:
            return False
        return any(key == s or key.endswith("." + s) for s in suffixes)

    def load_weights_from_shared(self, state_dict: dict[str, torch.Tensor]) -> bool:
        """Load either a matching state_dict or expand a shared (`side_split=False`) checkpoint into both US & USSR towers.

        Supports:
          - Shared -> side_split expansion (both legacy `use_tower_net=False` and router `use_tower_net=True`)
          - Legacy side_split (`self` + `ussr_net.`) -> router (`us_net.` + `ussr_net.`) migration
          - Function-preserving warm-start when enabling optional zero-init v4/v5/v7/v8 heads/projections

        Returns True if a shared checkpoint was expanded into both side towers, False otherwise.
        """
        if self._is_router:
            assert self.us_net is not None and self.ussr_net is not None
            has_us = any(k.startswith("us_net.") for k in state_dict)
            has_ussr = any(k.startswith("ussr_net.") for k in state_dict)
            if has_us:
                missing, unexpected = self.load_state_dict(state_dict, strict=False)
                bad_missing = [k for k in missing if not self._is_optional_warm_start_key(k)]
                if bad_missing or unexpected:
                    raise RuntimeError(
                        f"Router checkpoint warm-start key mismatch: missing={bad_missing}, unexpected={unexpected}"
                    )
                return False
            if has_ussr:
                # Legacy side_split (`self` = US, `ussr_net.` = USSR) -> router (`us_net.`, `ussr_net.`)
                us_sd = {k: v for k, v in state_dict.items() if not k.startswith("ussr_net.")}
                ussr_sd = {
                    k[len("ussr_net."):]: v for k, v in state_dict.items() if k.startswith("ussr_net.")
                }
                for label, tower, sd_part in (("US", self.us_net, us_sd), ("USSR", self.ussr_net, ussr_sd)):
                    missing, unexpected = tower.load_state_dict(sd_part, strict=False)
                    bad_missing = [k for k in missing if not tower._is_optional_warm_start_key(k)]
                    if bad_missing or unexpected:
                        raise RuntimeError(
                            f"Legacy side_split->router {label} tower mismatch: missing={bad_missing}, unexpected={unexpected}"
                        )
                return False
            # Shared checkpoint -> expand into both us_net and ussr_net
            for label, tower in (("US", self.us_net), ("USSR", self.ussr_net)):
                missing, unexpected = tower.load_state_dict(state_dict, strict=False)
                bad_missing = [k for k in missing if not tower._is_optional_warm_start_key(k)]
                if bad_missing or unexpected:
                    raise RuntimeError(
                        f"Shared->router {label} tower mismatch: missing={bad_missing}, unexpected={unexpected}"
                    )
            return True

        if self.ussr_net is not None and not any(k.startswith("ussr_net.") for k in state_dict):
            missing, unexpected = self.load_state_dict(state_dict, strict=False)
            bad_missing = [
                k for k in missing if not k.startswith("ussr_net.") and not self._is_optional_warm_start_key(k)
            ]
            if bad_missing or unexpected:
                raise RuntimeError(
                    f"Shared->side_split warm-start key mismatch: missing={bad_missing}, unexpected={unexpected}"
                )
            u_missing, u_unexpected = self.ussr_net.load_state_dict(state_dict, strict=False)
            bad_u_missing = [k for k in u_missing if not self._is_optional_warm_start_key(k)]
            if bad_u_missing or u_unexpected:
                raise RuntimeError(
                    f"Shared->side_split USSR tower mismatch: missing={bad_u_missing}, unexpected={u_unexpected}"
                )
            return True

        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        bad_missing = [k for k in missing if not self._is_optional_warm_start_key(k)]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"Checkpoint warm-start key mismatch: missing={bad_missing}, unexpected={unexpected}"
            )
        return False

    def _encode_public(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor | None,
        recycle_delta: dict[str, torch.Tensor] | None = None,
        card_belief: torch.Tensor | None = None,
        belief_recycle_card_delta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B = obs.shape[0]
        device = obs.device
        dtype = obs.dtype
        fv = 2 if self._feature_version_ge2 else 1
        own_known = self._has_own_known

        if self._has_extra_obs:
            if obs.shape[-1] < self._expected_obs_width:
                raise ValueError(
                    f"Observation width {obs.shape[-1]} < required {self._expected_obs_width} for obs_features={self.cfg.obs_features}"
                )
            board, cards, glob, ops_budget, last_play_country, last_play_glob = split_obs_with_extras(
                obs,
                has_ops_budget=self._has_ops_budget,
                has_last_play=self._has_last_play,
            )
        else:
            board, cards, glob = split_raw_obs(obs)  # (B, 84, 26), (B, 110, 14), (B, 100)
            ops_budget = None
            last_play_country = None
            last_play_glob = None

        is_macro = compute_decision_is_macro(glob)  # (B,)

        # 1. Country entity embeddings (B, 84, d)
        country_e = self.board_feat_proj(board) + self.kind_emb.weight[KIND_COUNTRY].view(1, 1, -1)
        if self.cfg.use_entity_identities:
            c_id = self.country_id_emb.weight + self.country_content_proj(self.country_content.to(dtype))
            country_e = country_e + c_id.unsqueeze(0)
        if self.cfg.use_consequences:
            conseq = compute_country_consequences(
                board,
                cards,
                glob,
                self.country_region,
                self.region_scoring_card_idx,
                feature_version=fv,
            )
            country_e = country_e + self.country_conseq_proj(conseq)
        if last_play_country is not None:
            country_e = country_e + self.country_last_play_proj(last_play_country)

        # 2. Region entity embeddings (B, 6, d)
        reg_feats = compute_region_features(
            board,
            cards,
            glob,
            self.region_country_mask.to(dtype),
            self.region_scoring_card_idx,
            feature_version=fv,
            own_known=own_known,
        )
        region_e = self.region_feat_proj(reg_feats) + self.kind_emb.weight[KIND_REGION].view(1, 1, -1)
        if self.cfg.use_entity_identities:
            region_e = region_e + self.region_id_emb.weight.unsqueeze(0)

        # 3. Card entity embeddings for all 110 cards (B, 110, d)
        card_e = self.card_feat_proj(cards) + self.kind_emb.weight[KIND_CARD].view(1, 1, -1)
        if self.cfg.use_entity_identities:
            k_id = self.card_id_emb.weight + self.card_content_proj(self.card_content.to(dtype))
            card_e = card_e + k_id.unsqueeze(0)
        card_defcon: torch.Tensor | None = None
        if self.cfg.use_card_defcon_features:
            card_defcon = compute_card_defcon_features(
                glob,
                self.card_defcon_static.to(dtype),
                self.card_ops.to(dtype),
                self.card_side,
                feature_version=fv,
            )
            card_e = card_e + self.card_defcon_proj(card_defcon)
        card_event_status: torch.Tensor | None = None
        if self.cfg.use_card_event_status:
            card_event_status = compute_card_event_status(
                board,
                cards,
                glob,
                self.card_side,
                self.card_is_scoring,
                feature_version=fv,
                has_relative_effects=self._has_relative_effects,
            )
            card_e = card_e + self.card_event_status_proj(card_event_status)
        card_belief_t: torch.Tensor | None = None
        if self.cfg.use_card_belief:
            if card_belief is not None:
                card_belief_t = card_belief.to(device=device, dtype=dtype)
            else:
                card_belief_t = torch.zeros(B, NUM_CARDS, CARD_BELIEF_DIM, device=device, dtype=dtype)
            card_e = card_e + self.card_belief_proj(card_belief_t)
        if belief_recycle_card_delta is not None:
            card_e = card_e + belief_recycle_card_delta

        # 4. Five pooled card-zone slots with AlphaDefect identity-binding residual MLP
        card_bound = card_e + self.bind_pool_out(F.gelu(self.bind_pool_in(card_e)))  # (B, 110, d)
        if fv >= 2 or own_known:
            # Exclude own revealed hand cards from KNOWN_OPP_HAND pool when OWN_KNOWN bit is active
            known_opp_clean = cards[..., SLOT_KNOWN_OPP_HAND] * (1.0 - cards[..., SLOT_MY_HAND])
            pool_weights = torch.stack(
                [known_opp_clean if s == SLOT_KNOWN_OPP_HAND else cards[..., s] for s in POOLED_CARD_SLOTS],
                dim=1,
            )  # (B, 5, 110)
        else:
            pool_weights = torch.stack(
                [cards[..., s] for s in POOLED_CARD_SLOTS], dim=1
            )  # (B, 5, 110)
        pool_counts = pool_weights.sum(dim=-1, keepdim=True)  # (B, 5, 1)
        pool_mean = torch.bmm(pool_weights, card_bound) / pool_counts.clamp(min=1.0)  # (B, 5, d)
        pool_e = (
            pool_mean
            + self.pool_emb.unsqueeze(0)
            + torch.log1p(pool_counts) * self.pool_n.unsqueeze(0)
            + self.kind_emb.weight[KIND_CARD_POOL].view(1, 1, -1)
        )  # (B, 5, d)

        # 5. Active resolving card pre-summary added to global token
        active_w = cards[..., SLOT_ACTIVE_CARD]  # (B, 110)
        active_denom = active_w.sum(dim=-1, keepdim=True).clamp(min=1.0)
        active_pre = torch.bmm(active_w.unsqueeze(1), card_e).squeeze(1) / active_denom  # (B, d)
        glob_vec = (
            self.glob_feat_proj(glob)
            + active_pre
            + self.kind_emb.weight[KIND_GLOBAL].view(1, -1)
        )
        if self._glob_extra_dim > 0:
            if ops_budget is not None and last_play_glob is not None:
                glob_extra = torch.cat([ops_budget, last_play_glob], dim=-1)
            else:
                glob_extra = ops_budget if ops_budget is not None else last_play_glob
            assert glob_extra is not None
            # Explicit dtype cast avoids PyTorch 2.5 Inductor fusing Float32 + BF16 Linear into invalid addmm
            glob_vec = glob_vec + self.glob_extra_proj(glob_extra).to(glob_vec.dtype)
        if self.cfg.use_ar_slack_globals:
            ar_slack = compute_ar_slack_globals(
                cards,
                glob,
                self.card_ops.to(dtype),
                self.card_is_scoring.to(dtype),
                self.card_defcon_static.to(dtype),
                self.card_side,
                has_relative_effects=self._has_relative_effects,
            )
            glob_vec = glob_vec + self.ar_slack_proj(ar_slack).to(glob_vec.dtype)
        glob_e = glob_vec.unsqueeze(1)  # (B, 1, d)

        # Optional recycling delta injection (second pass)
        if recycle_delta is not None:
            glob_e = glob_e + recycle_delta["glob"].unsqueeze(1)
            country_e = country_e + recycle_delta["country"]
            card_e = card_e + recycle_delta["card"]

        # 6. Select up to max_attended_cards salient cards to enter Transformer attention
        fixed_len = 1 + NUM_REGIONS + NUM_COUNTRIES + NUM_CARD_POOLS
        d_model = card_e.shape[-1]
        static_all_cards = self._static_all_cards
        if static_all_cards:
            sal_card_e = card_e  # (B, 110, d)
            pad_mask: torch.Tensor | None = None
            sal_idx: torch.Tensor | None = None
            sal_valid: torch.Tensor | None = None
        else:
            sal_idx, sal_valid = select_attended_cards(
                cards,
                action_mask,
                self.cfg.max_attended_cards,
                card_belief=card_belief_t,
                feature_version=fv,
                card_is_scoring=self.card_is_scoring if fv >= 2 else None,
                card_defcon_static=self.card_defcon_static if fv >= 2 else None,
                own_known=own_known,
            )
            sal_card_e = torch.gather(card_e, 1, sal_idx.unsqueeze(-1).expand(-1, -1, d_model))  # (B, M, d)
            pad_mask = torch.zeros(B, fixed_len + sal_idx.shape[1], dtype=torch.bool, device=device)
            pad_mask[:, fixed_len:] = ~sal_valid

        # Concatenate full entity sequence: [Global(1), Regions(6), Countries(84), Pools(5), SalientCards(M)]
        seq = torch.cat([glob_e, region_e, country_e, pool_e, sal_card_e], dim=1)  # (B, 96+M, d)

        c_start = 1 + NUM_REGIONS
        c_end = c_start + NUM_COUNTRIES
        if self.cfg.use_graph_attn_bias:
            L = seq.shape[1]
            attn_dtype = seq.dtype
            c_bias = (
                self.graph_hop_bias(self.country_hop_dist).permute(2, 0, 1)
                + self.graph_same_region_bias[:, None, None] * self.country_same_region.unsqueeze(0)
            ).to(attn_dtype)  # (n_heads, 84, 84)
            attn_bias = F.pad(c_bias.unsqueeze(0), (c_start, L - c_end, c_start, L - c_end), value=0.0)
            if pad_mask is not None:
                pad_bias = torch.zeros((B, 1, 1, L), device=device, dtype=attn_dtype).masked_fill(
                    pad_mask[:, None, None, :], float("-inf")
                )
                full_mask = (attn_bias + pad_bias).reshape(B * self.cfg.n_heads, L, L)
            else:
                full_mask = attn_bias.expand(B, self.cfg.n_heads, L, L).reshape(B * self.cfg.n_heads, L, L)
            enc = self.out_norm(self.encoder(seq, mask=full_mask))
        elif pad_mask is not None:
            enc = self.out_norm(self.encoder(seq, src_key_padding_mask=pad_mask))
        else:
            enc = self.out_norm(self.encoder(seq))

        # Slice encoded representations back out
        glob_repr = enc[:, 0, :]                                            # (B, d)
        reg_repr = enc[:, 1 : 1 + NUM_REGIONS, :]                           # (B, 6, d)
        country_repr = enc[:, c_start:c_end, :]                             # (B, 84, d)
        sal_card_repr = enc[:, fixed_len:, :]                               # (B, M, d)

        if static_all_cards:
            card_repr = sal_card_repr
        else:
            assert sal_idx is not None and sal_valid is not None
            # Scatter encoded salient card representations back into (B, 110, d) out-of-place
            # Optional dedicated LayerNorm aligns unattended card_e scale with post-out_norm attended tokens
            base_card_e = (
                self.unattended_card_norm(card_e) if self.unattended_card_norm is not None else card_e
            )
            sal_idx_exp = sal_idx.unsqueeze(-1).expand(-1, -1, d_model)
            valid_f = sal_valid.unsqueeze(-1).to(base_card_e.dtype)
            existing = torch.gather(base_card_e, 1, sal_idx_exp)
            blended = sal_card_repr * valid_f + existing * (1.0 - valid_f)
            card_repr = base_card_e.scatter(1, sal_idx_exp, blended)

        # Active card post-Transformer representation
        active_repr = torch.bmm(active_w.unsqueeze(1), card_repr).squeeze(1) / active_denom

        return {
            "glob": glob_repr,
            "region": reg_repr,
            "country": country_repr,
            "card": card_repr,
            "active_card": active_repr,
            "is_macro": is_macro,
            "raw_cards": cards,
            "raw_glob": glob,
            "card_defcon": card_defcon,
            "card_event_status": card_event_status,
            "card_belief": card_belief_t,
        }

    def _score_candidates(self, enc: dict[str, torch.Tensor]) -> torch.Tensor:
        act_table = self.act_type_emb(self.action_type_idx)  # (220, d)
        logits_macro = self.cand_macro(
            enc["card"],
            enc["country"],
            enc["region"],
            enc["active_card"],
            enc["glob"],
            self.none_ref,
            act_table,
            self.country_region,
        )
        if not self.cfg.separate_macro_micro:
            return logits_macro
        logits_micro = self.cand_micro(
            enc["card"],
            enc["country"],
            enc["region"],
            enc["active_card"],
            enc["glob"],
            self.none_ref,
            act_table,
            self.country_region,
        )
        return torch.where(enc["is_macro"].unsqueeze(-1), logits_macro, logits_micro)

    def _encode_privileged(
        self,
        opp_true_hand: torch.Tensor | None,
        raw_glob: torch.Tensor,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        card_defcon: torch.Tensor | None = None,
        card_event_status: torch.Tensor | None = None,
        card_belief: torch.Tensor | None = None,
    ) -> torch.Tensor:
        d = self.cfg.d_model
        if not self.cfg.use_privileged_critic or opp_true_hand is None:
            return torch.zeros(batch_size, d, device=device, dtype=dtype)

        h = opp_true_hand.to(device=device, dtype=dtype)  # (B, 110)
        card_vecs = self.priv_card_emb.weight + self.priv_content_proj(self.card_content.to(dtype))  # (110, d)
        cnt = h.sum(dim=-1, keepdim=True).clamp(min=1.0)
        use_dyn = (
            (self.cfg.use_card_defcon_features and card_defcon is not None)
            or (self.cfg.use_card_event_status and card_event_status is not None)
            or (self.cfg.use_card_belief and card_belief is not None)
        )
        if use_dyn:
            dyn_vecs = card_vecs.unsqueeze(0).expand(batch_size, -1, -1)  # (B, 110, d)
            if self.cfg.use_card_defcon_features and card_defcon is not None:
                dyn_vecs = dyn_vecs + self.priv_defcon_proj(card_defcon)
            if self.cfg.use_card_event_status and card_event_status is not None:
                dyn_vecs = dyn_vecs + self.priv_event_status_proj(card_event_status)
            if self.cfg.use_card_belief and card_belief is not None:
                dyn_vecs = dyn_vecs + self.priv_belief_proj(card_belief)
            hand_pool = torch.bmm(h.unsqueeze(1), dyn_vecs).squeeze(1) / cnt  # (B, d)
        else:
            hand_pool = torch.matmul(h, card_vecs) / cnt  # (B, d)

        i_am_us = raw_glob[:, 61]
        priv_scalars = compute_privileged_scalars(
            h,
            self.card_ops.to(dtype),
            self.card_is_scoring.to(dtype),
            self.card_side,
            i_am_us,
            self.region_scoring_card_idx,
        )
        scalar_vec = self.priv_scalar_proj(priv_scalars)
        priv = self.priv_fuse(torch.cat([hand_pool, scalar_vec], dim=-1))

        # Apply privileged dropout during training so critic stays calibrated when priv=0 at search time
        if self.training and self.cfg.priv_dropout > 0.0:
            keep = (torch.rand(batch_size, 1, device=device) >= self.cfg.priv_dropout).to(dtype)
            priv = priv * keep
        return priv

    def _compute_calibrated_hidden_belief(
        self,
        opp_hand_logits: torch.Tensor,
        cards: torch.Tensor,
        glob: torch.Tensor,
    ) -> torch.Tensor:
        """Renormalize detached `sigmoid(opp_hand_logits)` on hidden cards to exact public `n_opp_unk`."""
        with torch.no_grad():
            probs = torch.sigmoid(opp_hand_logits.float())
            hidden = (cards[..., SLOT_DECK_OR_HIDDEN] > 0.5).float()
            opp_hand_total = torch.round(glob[:, 70].float() * 10.0)
            known_opp = (
                (cards[..., SLOT_KNOWN_OPP_HAND] > 0.5)
                & (cards[..., SLOT_MY_HAND] <= 0.5)
                & self.not_china_mask.unsqueeze(0)
            )
            phase_int = torch.round(glob[:, 9].float() * 6.0)
            hl_stage = torch.round(glob[:, 72 + 19].float() * 3.0)
            in_hl_s1 = (phase_int == 1.0) & (hl_stage == 1.0)
            act_c = cards[..., SLOT_ACTIVE_CARD].float()
            is_hl_committed = in_hl_s1.unsqueeze(-1) & (((act_c > 0.2) & (act_c < 0.45)) | (act_c > 0.85))
            known_opp = known_opp & (~is_hl_committed)
            n_opp_unk = torch.clamp(opp_hand_total - known_opp.float().sum(dim=-1), min=0.0)
            w = probs * hidden
            scale = n_opp_unk.unsqueeze(-1) / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            p_cal = torch.clamp(w * scale, 0.0, 1.0)
            return p_cal.unsqueeze(-1).to(cards.dtype)

    def _forward_single(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor | None = None,
        opp_true_hand: torch.Tensor | None = None,
        card_belief: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Single-tower forward pass (used directly when `side_split=False` or on a single side's rows)."""
        base_mask = action_mask[:, :BASE_ACTION_SIZE] if action_mask is not None else None
        enc = self._encode_public(obs, base_mask, card_belief=card_belief)

        # Optional Tier 1F neural belief recycling pass (strictly public, detached belief feedback)
        belief_delta: torch.Tensor | None = None
        if self.cfg.use_belief_recycling and self.cfg.use_opp_hand_aux:
            with torch.no_grad():
                if self.cfg.use_per_card_opp_hand_head:
                    p1_opp_logits = self.opp_hand_head(enc["card"], enc["glob"])
                else:
                    p1_opp_logits = self.opp_hand_head(enc["glob"])
                p_cal = self._compute_calibrated_hidden_belief(
                    p1_opp_logits, enc["raw_cards"], enc["raw_glob"]
                )
            belief_delta = self.belief_recycle_proj(p_cal)
            enc = self._encode_public(
                obs,
                base_mask,
                card_belief=card_belief,
                belief_recycle_card_delta=belief_delta,
            )

        logits = self._score_candidates(enc)

        # Optional AlphaDefect-style recycling pass (no grad through pass 1, policy-only feedback)
        if self.cfg.recycle:
            with torch.no_grad():
                m_logits = logits
                if base_mask is not None:
                    m_logits = logits.masked_fill(base_mask <= 0, _logit_mask_value(logits.dtype))
                probs = F.softmax(m_logits.float(), dim=-1).to(obs.dtype)
                logp = F.log_softmax(m_logits.float(), dim=-1).clamp(min=-20.0).to(obs.dtype) / 10.0
                ent = -(probs * (logp * 10.0)).sum(dim=-1, keepdim=True) / 5.0
                top2 = probs.topk(2, dim=-1).values
                glob_stat = torch.cat([ent, top2[:, :1], top2[:, :1] - top2[:, 1:2]], dim=-1)
                card_stat = torch.stack([probs[:, :NUM_CARDS], logp[:, :NUM_CARDS]], dim=-1)
                c_end = ACT_NODE_OFFSET + NUM_COUNTRIES
                country_stat = torch.stack([probs[:, ACT_NODE_OFFSET:c_end], logp[:, ACT_NODE_OFFSET:c_end]], dim=-1)
            rec = {
                "glob": self.rcy_glob_proj(glob_stat),
                "card": self.rcy_card_proj(card_stat),
                "country": self.rcy_country_proj(country_stat),
            }
            enc = self._encode_public(
                obs,
                base_mask,
                recycle_delta=rec,
                card_belief=card_belief,
                belief_recycle_card_delta=belief_delta,
            )
            logits = self._score_candidates(enc)

        if base_mask is not None:
            logits = logits.masked_fill(base_mask <= 0, _logit_mask_value(logits.dtype))

        # Asymmetric Critic branch (privileged input NEVER touches policy logits)
        g = enc["glob"]
        if self.cfg.use_privileged_critic:
            priv = self._encode_privileged(
                opp_true_hand,
                enc["raw_glob"],
                g.shape[0],
                g.device,
                g.dtype,
                card_defcon=enc["card_defcon"],
                card_event_status=enc["card_event_status"],
                card_belief=enc["card_belief"],
            )
            val_in = torch.cat([g, priv], dim=-1)
        else:
            val_in = g

        v_macro = self.value_macro(val_in).squeeze(-1)
        if self.cfg.separate_macro_micro:
            v_micro = self.value_micro(val_in).squeeze(-1)
            v_scalar = torch.where(enc["is_macro"], v_macro, v_micro)
        else:
            v_scalar = v_macro

        out: dict[str, torch.Tensor] = {
            "logits": logits,
            "value_scalar": v_scalar,
            "value": v_scalar,
            "is_macro": enc["is_macro"],
        }

        if self.cfg.use_hl_gauss:
            hl_in = val_in.detach() if self.cfg.hl_detach_trunk else val_in
            hl_macro = self.value_hl_macro(hl_in)
            if self.cfg.separate_macro_micro:
                hl_micro = self.value_hl_micro(hl_in)
                hl_logits = torch.where(enc["is_macro"].unsqueeze(-1), hl_macro, hl_micro)
            else:
                hl_logits = hl_macro
            hl_probs = F.softmax(hl_logits.float(), dim=-1)
            v_hl = (hl_probs * self.hl_centers.float().unsqueeze(0)).sum(dim=-1).to(v_scalar.dtype)
            out["value_hl_logits"] = hl_logits
            out["value_hl"] = v_hl
            # Blend scalar + categorical expectation for value prediction (stable from step 0)
            out["value"] = 0.5 * (v_scalar + v_hl)

        if self.cfg.use_public_critic_head:
            v_pub_macro = self.pub_value_macro(g).squeeze(-1)
            if self.cfg.separate_macro_micro:
                v_pub_micro = self.pub_value_micro(g).squeeze(-1)
                v_pub = torch.where(enc["is_macro"], v_pub_macro, v_pub_micro)
            else:
                v_pub = v_pub_macro
            out["value_public"] = v_pub
            # At public eval/IS-MCTS inference (opp_true_hand=None), expose calibrated public critic as `value`
            if (not self.training) and (opp_true_hand is None):
                out["value"] = v_pub

        if self.cfg.use_opp_hand_aux:
            if self.cfg.use_per_card_opp_hand_head:
                out["opp_hand_logits"] = self.opp_hand_head(enc["card"], g)
            else:
                out["opp_hand_logits"] = self.opp_hand_head(g)

        return out

    def _run_tower(
        self,
        tower: AlphaStruggleNet,
        obs: torch.Tensor,
        action_mask: torch.Tensor | None,
        opp_true_hand: torch.Tensor | None,
        card_belief: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if tower.training and tower._compiled_forward_single is not None:
            return tower._compiled_forward_single(
                obs, action_mask=action_mask, opp_true_hand=opp_true_hand, card_belief=card_belief
            )
        return tower._forward_single(
            obs, action_mask=action_mask, opp_true_hand=opp_true_hand, card_belief=card_belief
        )

    def forward(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor | None = None,
        opp_true_hand: torch.Tensor | None = None,
        card_belief: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass.

        When `cfg.side_split=True`, automatically routes US rows (`obs[:, 3785] > 0.5`) through the US tower
        (`self.us_net` when `use_tower_net=True`, else `self`) and USSR rows (`obs[:, 3785] <= 0.5`) through
        `self.ussr_net` at 1.0x FLOPs per decision.
        """
        us_tower = self.us_net if self._is_router else self
        assert us_tower is not None
        if self.ussr_net is None:
            return self._run_tower(
                us_tower, obs, action_mask=action_mask, opp_true_hand=opp_true_hand, card_belief=card_belief
            )

        is_us = obs[:, GLOBAL_SLICE.start + 61] > 0.5
        i_us = torch.nonzero(is_us, as_tuple=False).squeeze(-1)
        i_ussr = torch.nonzero(~is_us, as_tuple=False).squeeze(-1)

        if i_ussr.numel() == 0:
            out = self._run_tower(
                us_tower, obs, action_mask=action_mask, opp_true_hand=opp_true_hand, card_belief=card_belief
            )
            if self.training:
                zero_touch = sum(p.sum() for p in self.ussr_net.parameters()) * 0.0
                out["value_scalar"] = out["value_scalar"] + zero_touch
            return out

        if i_us.numel() == 0:
            out = self._run_tower(
                self.ussr_net, obs, action_mask=action_mask, opp_true_hand=opp_true_hand, card_belief=card_belief
            )
            if self.training:
                us_params = (
                    us_tower.parameters()
                    if self._is_router
                    else (p for n, p in self.named_parameters() if not n.startswith("ussr_net."))
                )
                zero_touch = sum(p.sum() for p in us_params) * 0.0
                out["value_scalar"] = out["value_scalar"] + zero_touch
            return out

        m_us = action_mask.index_select(0, i_us) if action_mask is not None else None
        m_ussr = action_mask.index_select(0, i_ussr) if action_mask is not None else None
        p_us = opp_true_hand.index_select(0, i_us) if opp_true_hand is not None else None
        p_ussr = opp_true_hand.index_select(0, i_ussr) if opp_true_hand is not None else None
        b_us = card_belief.index_select(0, i_us) if card_belief is not None else None
        b_ussr = card_belief.index_select(0, i_ussr) if card_belief is not None else None

        out_us = self._run_tower(
            us_tower, obs.index_select(0, i_us), action_mask=m_us, opp_true_hand=p_us, card_belief=b_us
        )
        out_ussr = self._run_tower(
            self.ussr_net, obs.index_select(0, i_ussr), action_mask=m_ussr, opp_true_hand=p_ussr, card_belief=b_ussr
        )

        order = torch.argsort(torch.cat([i_us, i_ussr], dim=0))
        return {
            k: torch.cat([out_us[k], out_ussr[k]], dim=0).index_select(0, order)
            for k in out_us
        }

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor,
        greedy: bool = False,
        temperature: float = 1.0,
        card_belief: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast inference helper (strictly public observation, zero privileged info)."""
        out = self.forward(obs, action_mask=action_mask, opp_true_hand=None, card_belief=card_belief)
        logits = out["logits"]
        if greedy:
            actions = logits.argmax(dim=-1)
            logp = F.log_softmax(logits.float(), dim=-1).gather(1, actions.unsqueeze(-1)).squeeze(-1)
        else:
            scaled = logits.float() / max(temperature, 1e-6)
            dist = torch.distributions.Categorical(logits=scaled)
            actions = dist.sample()
            logp = dist.log_prob(actions)
        return actions, logp, out["value"].float()
