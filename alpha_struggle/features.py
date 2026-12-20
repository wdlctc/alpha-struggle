"""Vectorized entity-record parsing and engine-computed consequences for Twilight Struggle.

Translates DeepStruggle's raw v2.3 flat observation `(B, 3824)` and legal action mask `(B, 220)`
into structured AlphaDefect-style entity records:
  - 84 Country records with raw board features + computed tactical consequences
    (exact Ops cost to flip control including 2x enemy-control penalty, 1-Op flip/break flags,
     overcontrol margin, expected coup swing & success prob, DEFCON suicide risk, scoring-card
     live/in-hand status for the country's region)
  - 6 Region summary records (battleground/country control counts, live scoring VP diff,
    presence/domination/control flags, region scoring card location)
  - 110 Card records + dynamically selected up to `MAX_ATTENDED_CARDS` (32) active/hand/legal
    card token indices + 5 card-zone pool masks (`DECK_OR_HIDDEN`, `DISCARD`, `REMOVED`,
    `ONGOING`, `KNOWN_OPP_HAND`)
  - Decision-level macro vs micro flag (macro = card selection / play-mode / op-mode;
    micro = country targeting / branch / confirm-done / die roll)
"""

from __future__ import annotations

import torch

from .content_table import (
    NUM_CARDS,
    NUM_COUNTRIES,
    NUM_REGIONS,
    REGION_PRIMARY_SCORING_CARD_IDX,
)

# Exact DeepStruggle v2.3 observation slices (verified against engine/include/ts/game_state.hpp)
BOARD_FEAT_DIM = 26
CARD_FEAT_DIM = 14
GLOBAL_FEAT_DIM = 100

BOARD_SLICE = slice(0, NUM_COUNTRIES * BOARD_FEAT_DIM)                       # 0..2184
CARD_SLICE = slice(2184, 2184 + NUM_CARDS * CARD_FEAT_DIM)                   # 2184..3724
GLOBAL_SLICE = slice(3724, 3724 + GLOBAL_FEAT_DIM)                           # 3724..3824
BASE_OBS_SIZE = 3824

# Base flat action slots (0..219)
BASE_ACTION_SIZE = 220
ACT_CARD_OFFSET = 0          # 0..109 (110)
ACT_RESOLUTION_OFFSET = 110  # 110..114 (5)
ACT_ROLL_DIE = 115           # 115 (1)
ACT_NODE_OFFSET = 116        # 116..199 (84)
ACT_BRANCH_OFFSET = 200      # 200..207 (8)
ACT_CONFIRM_DONE = 208       # 208 (1)
ACT_DEFCON_OFFSET = 209      # 209..213 (5)
ACT_REGION_OFFSET = 214      # 214..219 (6)

# Card location slot indices inside each 14-float card row
SLOT_DECK_OR_HIDDEN = 0
SLOT_MY_HAND = 1
SLOT_KNOWN_OPP_HAND = 2
SLOT_DISCARD = 3
SLOT_REMOVED = 4
SLOT_ONGOING = 5
SLOT_PEEKED = 6
SLOT_NOT_IN_GAME = 7
SLOT_ACTIVE_CARD = 13

# 5 pooled card zones (AlphaDefect-style summary slots)
POOLED_CARD_SLOTS = (
    SLOT_DECK_OR_HIDDEN,
    SLOT_DISCARD,
    SLOT_REMOVED,
    SLOT_ONGOING,
    SLOT_KNOWN_OPP_HAND,
)
NUM_CARD_POOLS = len(POOLED_CARD_SLOTS)

# Number of country consequences computed on top of the 26 engine board floats
COUNTRY_CONSEQ_DIM = 10
REGION_FEAT_DIM = 14
MAX_ATTENDED_CARDS = 32
CARD_DEFCON_STATIC_DIM = 2
CARD_DEFCON_DYN_DIM = 2
CARD_DEFCON_FEAT_DIM = CARD_DEFCON_STATIC_DIM + CARD_DEFCON_DYN_DIM  # 4
CARD_EVENT_STATUS_DIM = 4
CARD_BELIEF_DIM = 4


def split_raw_obs(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice raw v2.3 observation `(..., >=3824)` into `(board, cards, globals)`."""
    base = obs[..., :BASE_OBS_SIZE]
    prefix = base.shape[:-1]
    board = base[..., BOARD_SLICE].reshape(*prefix, NUM_COUNTRIES, BOARD_FEAT_DIM)
    cards = base[..., CARD_SLICE].reshape(*prefix, NUM_CARDS, CARD_FEAT_DIM)
    glob = base[..., GLOBAL_SLICE]
    return board, cards, glob


def compute_decision_is_macro(glob: torch.Tensor) -> torch.Tensor:
    """Return bool tensor `(B,)` marking macro strategic decisions vs micro tactical sub-steps.

    Macro decisions: SELECT_CARD (dt=1), SELECT_PLAY_MODE (dt=2), SELECT_OP_MODE (dt=4).
    Micro decisions: POINT_NODE (dt=5), CHOOSE_BRANCH (dt=6), ROLL_DIE (dt=7), etc.
    """
    # ctx_slots::DECISION_TYPE starts at global index 72 (one-hot of width 8)
    dt = glob[..., 72:80]
    macro_prob = dt[..., 1] + dt[..., 2] + dt[..., 4]
    return macro_prob > 0.5


def compute_country_consequences(
    board: torch.Tensor,
    cards: torch.Tensor,
    glob: torch.Tensor,
    country_region: torch.Tensor,
    region_scoring_card_idx: torch.Tensor,
) -> torch.Tensor:
    """Compute vectorized public-information tactical consequences `(B, 84, 10)`.

    Uses ONLY public information present in `(board, cards, glob)`.
    """
    my_inf = board[..., 0] * 10.0
    opp_inf = board[..., 1] * 10.0
    stab = board[..., 3] * 5.0
    is_bg = board[..., 4]
    my_ctrl = board[..., 5]
    opp_ctrl = board[..., 6]
    defcon1_hazard = board[..., 7]
    can_my_place = board[..., 19]
    can_my_coup = board[..., 21]

    # Raw influence needed to reach control (0 if already controlled)
    raw_deficit = torch.clamp(torch.maximum(stab - my_inf, opp_inf + stab - my_inf), min=0.0)

    # Exact Ops cost to gain control accounting for Twilight Struggle's 2x enemy-control rule:
    # While opponent controls country (opp_inf >= my_inf + stab), each +1 influence costs 2 Ops
    # until opponent control is broken (opp_inf - my_inf == stab - 1).
    opp_excess = torch.clamp(opp_inf - my_inf - stab + 1.0, min=0.0) * opp_ctrl
    # Points needed to break opp control cost 2 Ops each; remaining points cost 1 Op each.
    ops_to_flip = raw_deficit + opp_excess
    ops_to_flip_norm = torch.clamp(ops_to_flip / 10.0, 0.0, 1.5)

    pending_ops = glob[..., 72 + 12].unsqueeze(-1) * 5.0  # ctx_slots::PENDING_OPS_VALUE
    has_pending_ops = (pending_ops > 0.5).to(board.dtype)

    can_flip_now = ((raw_deficit > 0.5) & (ops_to_flip <= pending_ops + 1e-4) & (can_my_place > 0.5)).to(board.dtype)
    one_op_gains_ctrl = ((raw_deficit > 0.5) & (ops_to_flip <= 1.0 + 1e-4) & (can_my_place > 0.5)).to(board.dtype)
    one_op_breaks_opp = ((opp_ctrl > 0.5) & (opp_excess <= 1.0 + 1e-4) & (can_my_place > 0.5)).to(board.dtype)

    # Overcontrol / fragility margin: positive = buffer above control threshold, negative = deficit
    margin = torch.clamp((my_inf - (opp_inf + stab)) / 5.0, -1.5, 1.5)

    # Exact d6 coup roll expectation and success probability with current pending Ops (or 3-Op reference if 0)
    ref_ops = torch.where(has_pending_ops > 0.5, pending_ops, torch.full_like(pending_ops, 3.0))
    threshold = 2.0 * stab
    # For uniform die in {1, 2, 3, 4, 5, 6}:
    # success prob = clamp((6 + ref_ops - threshold) / 6, 0, 1)
    coup_success_prob = torch.clamp((6.0 + ref_ops - threshold) / 6.0, 0.0, 1.0) * can_my_coup
    # Expected positive swing E[max(0, d6 + ref_ops - 2*stab)]
    die_faces = torch.arange(1, 7, device=board.device, dtype=board.dtype).view(1, 1, 6)
    swing_per_face = torch.clamp(die_faces + ref_ops.unsqueeze(-1) - threshold.unsqueeze(-1), min=0.0)
    coup_exp_swing = (swing_per_face.mean(dim=-1) / 6.0) * can_my_coup

    # DEFCON risk of couping this country: 0.5 if degrades DEFCON (BG without Nuclear Subs), 1.0 if immediate suicide
    nuclear_subs = glob[..., 12 + 13].unsqueeze(-1)
    i_am_us = glob[..., 61].unsqueeze(-1)
    subs_protects = nuclear_subs * i_am_us
    degrades_defcon = is_bg * can_my_coup * (1.0 - subs_protects)
    coup_defcon_risk = torch.clamp(0.5 * degrades_defcon + 0.5 * defcon1_hazard, 0.0, 1.0)

    # Scoring card awareness per country's region:
    # Is the region's primary scoring card still live (MY_HAND or DECK_OR_HIDDEN) or in MY_HAND?
    reg_cards = cards[:, region_scoring_card_idx, :]  # (B, 6, 14)
    reg_scoring_in_hand = reg_cards[..., SLOT_MY_HAND]  # (B, 6)
    reg_scoring_live = torch.clamp(
        reg_cards[..., SLOT_MY_HAND]
        + reg_cards[..., SLOT_DECK_OR_HIDDEN]
        + reg_cards[..., SLOT_KNOWN_OPP_HAND],
        0.0,
        1.0,
    )
    country_scoring_live = reg_scoring_live[:, country_region]     # (B, 84)
    country_scoring_in_hand = reg_scoring_in_hand[:, country_region]  # (B, 84)

    return torch.stack(
        [
            ops_to_flip_norm,
            can_flip_now,
            one_op_gains_ctrl,
            one_op_breaks_opp,
            margin,
            coup_success_prob,
            coup_exp_swing,
            coup_defcon_risk,
            country_scoring_live,
            country_scoring_in_hand,
        ],
        dim=-1,
    )


def compute_region_features(
    board: torch.Tensor,
    cards: torch.Tensor,
    glob: torch.Tensor,
    region_country_mask: torch.Tensor,
    region_scoring_card_idx: torch.Tensor,
) -> torch.Tensor:
    """Compute structured regional summary features `(B, 6, 14)` from public state.

    `region_country_mask`: `(6, 84)` float32 binary membership matrix.
    """
    is_bg = board[..., 4]      # (B, 84)
    my_ctrl = board[..., 5]    # (B, 84)
    opp_ctrl = board[..., 6]   # (B, 84)

    # Counts per region: (B, 6)
    total_c = region_country_mask.sum(dim=-1).clamp(min=1.0).unsqueeze(0)          # (1, 6)
    total_bg = torch.matmul(is_bg, region_country_mask.T).clamp(min=1.0)           # (B, 6)
    my_c = torch.matmul(my_ctrl, region_country_mask.T)                            # (B, 6)
    opp_c = torch.matmul(opp_ctrl, region_country_mask.T)                          # (B, 6)
    my_bg = torch.matmul(my_ctrl * is_bg, region_country_mask.T)                   # (B, 6)
    opp_bg = torch.matmul(opp_ctrl * is_bg, region_country_mask.T)                 # (B, 6)

    my_pres = (my_c >= 1.0).to(board.dtype)
    opp_pres = (opp_c >= 1.0).to(board.dtype)
    my_dom = ((my_bg > opp_bg) & (my_c > opp_c) & (my_c > my_bg) & (my_bg >= 1.0)).to(board.dtype)
    opp_dom = ((opp_bg > my_bg) & (opp_c > my_c) & (opp_c > opp_bg) & (opp_bg >= 1.0)).to(board.dtype)
    my_all_bg = (my_bg >= total_bg - 0.5).to(board.dtype)
    opp_all_bg = (opp_bg >= total_bg - 0.5).to(board.dtype)

    # Live engine regional VP diff (globals[64..69], already canonicalized to my perspective)
    live_vp_diff = glob[..., 64:70]

    # Primary scoring card status for each region
    reg_cards = cards[:, region_scoring_card_idx, :]  # (B, 6, 14)
    sc_in_hand = reg_cards[..., SLOT_MY_HAND]
    sc_in_deck = reg_cards[..., SLOT_DECK_OR_HIDDEN]
    sc_in_discard = reg_cards[..., SLOT_DISCARD]

    return torch.stack(
        [
            my_c / total_c,
            opp_c / total_c,
            my_bg / total_bg,
            opp_bg / total_bg,
            (my_bg - opp_bg) / 6.0,
            my_pres,
            opp_pres,
            my_dom,
            opp_dom,
            my_all_bg,
            opp_all_bg,
            live_vp_diff,
            sc_in_hand,
            sc_in_deck - sc_in_discard,
        ],
        dim=-1,
    )


def select_attended_cards(
    cards: torch.Tensor,
    action_mask: torch.Tensor | None,
    max_cards: int = MAX_ATTENDED_CARDS,
    card_belief: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick up to `max_cards` salient card indices per batch item to enter full attention.

    Always prioritizes:
      1. Currently legal card actions (`action_mask[:, :110] > 0`)
      2. Active/resolving cards (`cards[:, :, SLOT_ACTIVE_CARD] > 0`)
      3. Cards in `MY_HAND`, `PEEKED`, `KNOWN_OPP_HAND`, `ONGOING`
      4. When `card_belief` is provided, unseen cards with high public Bayesian probability
         of being held by the opponent fill remaining attention slots.

    Returns:
      card_idx: `(B, max_cards)` int64 card indices in `[0..109]`
      card_valid: `(B, max_cards)` bool mask (`True` = real token, `False` = padding)
    """
    B = cards.shape[0]
    device = cards.device

    active = cards[..., SLOT_ACTIVE_CARD]
    in_hand = cards[..., SLOT_MY_HAND]
    peeked = cards[..., SLOT_PEEKED]
    known_opp = cards[..., SLOT_KNOWN_OPP_HAND]
    ongoing = cards[..., SLOT_ONGOING]

    # Priority score (strictly > 0 iff salient)
    score = (
        active * 8.0
        + in_hand * 4.0
        + peeked * 3.0
        + known_opp * 2.0
        + ongoing * 1.0
    )
    if action_mask is not None:
        legal_cards = (action_mask[:, :NUM_CARDS] > 0).to(score.dtype)
        score = score + legal_cards * 16.0
    if card_belief is not None:
        hidden = cards[..., SLOT_DECK_OR_HIDDEN]
        # Give high-posterior unseen cards (e.g. surviving old-era held-card candidates)
        # sub-1.0 priority so they never displace hand/known/ongoing cards, only fill spare slots.
        score = score + hidden * card_belief[..., 0].to(score.dtype) * 0.5

    # Small deterministic tie-breaker by card index
    tie = torch.arange(NUM_CARDS, device=device, dtype=score.dtype).unsqueeze(0) * 1e-5
    top_vals, top_idx = torch.topk(score + tie, k=max_cards, dim=1, largest=True, sorted=True)
    # A card is valid iff its actual priority score > 0
    raw_top = torch.gather(score, 1, top_idx)
    valid = raw_top > 0.0
    return top_idx, valid


def compute_privileged_scalars(
    opp_true_hand: torch.Tensor,
    card_ops: torch.Tensor,
    card_is_scoring: torch.Tensor,
    card_side: torch.Tensor,
    i_am_us: torch.Tensor,
    region_scoring_card_idx: torch.Tensor,
) -> torch.Tensor:
    """Compute compact privileged scalar summary `(B, 14)` from opponent's true hand (Critic ONLY).

    Features:
      0: opp hand size / 10
      1: opp total Ops / 30
      2: opp mean Ops / 4
      3: opp max Ops / 4
      4: opp count of 4-Op cards / 4
      5: opp scoring card count / 3
      6: opp own-side event count / 8
      7: opp my-side event count / 8
      8..13: whether opponent holds each of the 6 primary regional scoring cards
    """
    h = opp_true_hand.to(card_ops.dtype)  # (B, 110)
    cnt = h.sum(dim=-1)
    total_ops = (h * card_ops.unsqueeze(0)).sum(dim=-1)
    mean_ops = total_ops / cnt.clamp(min=1.0)
    max_ops = (h * card_ops.unsqueeze(0)).max(dim=-1).values
    ops4_cnt = (h * (card_ops >= 3.5).to(h.dtype).unsqueeze(0)).sum(dim=-1)
    scoring_cnt = (h * card_is_scoring.unsqueeze(0)).sum(dim=-1)

    # Canonicalize card side relative to ME (+1 = my event, -1 = opp event)
    my_sign = torch.where(i_am_us > 0.5, 1.0, -1.0).unsqueeze(-1)  # (B, 1)
    rel_side = card_side.to(h.dtype).unsqueeze(0) * my_sign         # (B, 110)
    opp_own_ev = (h * (rel_side < -0.5).to(h.dtype)).sum(dim=-1)
    opp_my_ev = (h * (rel_side > 0.5).to(h.dtype)).sum(dim=-1)

    opp_reg_scoring = h[:, region_scoring_card_idx]  # (B, 6)

    base = torch.stack(
        [
            cnt / 10.0,
            total_ops / 30.0,
            mean_ops / 4.0,
            max_ops / 4.0,
            ops4_cnt / 4.0,
            scoring_cnt / 3.0,
            opp_own_ev / 8.0,
            opp_my_ev / 8.0,
        ],
        dim=-1,
    )
    return torch.cat([base, opp_reg_scoring], dim=-1)


def compute_card_defcon_features(
    glob: torch.Tensor,
    card_defcon_static: torch.Tensor,
    card_ops: torch.Tensor,
    card_side: torch.Tensor,
) -> torch.Tensor:
    """Compute focused 4-dim per-card DEFCON-suicide features `(B, 110, 4)` from strictly public state.

    Static dims [0..1] (exact engine metadata from `content_table.py`):
      0: mandatory_defcon_drop   (#4 Duck & Cover, #50 We Will Bury You, #89 KAL-007)
      1: indirect_defcon_suicide (#5 Five Year Plan, #26 CIA Created, #49 Missile Envy,
                                  #62 Lone Gunman, #67 Grain Sales, #85 Star Wars, #91 Ortega)

    Dynamic state-aware dims [2..3] (canonicalized to acting player's perspective):
      2: defcon2_lethal_to_me    (DEFCON <= 2 AND (mandatory_drop OR opp-side indirect_defcon_suicide))
      3: defcon2_trap_for_opp    (DEFCON <= 2 AND my-side (mandatory_drop OR indirect_defcon_suicide))
    """
    del card_ops  # kept in signature for clean compatibility
    B = glob.shape[0]
    dtype = glob.dtype

    static_b = card_defcon_static.to(dtype=dtype).unsqueeze(0).expand(B, -1, -1)  # (B, 110, 2)
    mandatory = static_b[..., 0]   # (B, 110)
    indirect = static_b[..., 1]    # (B, 110)

    # Public globals (verified against observation.cpp):
    #   globals[1]  = state.defcon / 5.0
    #   globals[61] = I_AM_US (1.0 for US, 0.0 for USSR)
    defcon_le_2 = (glob[:, 1] < 0.45).unsqueeze(-1)  # (B, 1) bool

    i_am_us = glob[:, 61] > 0.5
    my_sign = torch.where(i_am_us, 1.0, -1.0).to(dtype).unsqueeze(-1)  # (B, 1)
    rel_side = card_side.to(dtype).unsqueeze(0) * my_sign              # (B, 110): +1 my event, -1 opp event, 0 neutral
    is_opp_card = rel_side < -0.5
    is_my_card = rel_side > 0.5

    # Dim 2: Lethal/high-risk DEFCON-1 hazard for ME if triggered on my Action Round at DEFCON <= 2
    lethal_to_me = (defcon_le_2 & ((mandatory > 0.5) | ((indirect > 0.5) & is_opp_card))).to(dtype)

    # Dim 3: Offensive DEFCON trap against the opponent at DEFCON <= 2
    trap_for_opp = (defcon_le_2 & ((mandatory > 0.5) | (indirect > 0.5)) & is_my_card).to(dtype)

    dyn = torch.stack([lethal_to_me, trap_for_opp], dim=-1)  # (B, 110, 2)
    return torch.cat([static_b, dyn], dim=-1)  # (B, 110, 4)


def compute_card_event_status(
    board: torch.Tensor,
    cards: torch.Tensor,
    glob: torch.Tensor,
    card_side: torch.Tensor,
    card_is_scoring: torch.Tensor,
) -> torch.Tensor:
    """Compute exact 4-dim per-card event cancellation & prerequisite status `(B, 110, 4)` from public state.

    Matches C++ `CardHandlers::can_trigger_event` & `event_has_effect` (`card_dispatcher.cpp:129-300`):
      0: event_canceled         (permanently/currently prevented: Socialist Govts, Arab-Israeli War,
                                 Willy Brandt, Muslim Rev, Flower Power, OPEC, Cambridge Five in Late War, China Card)
      1: precond_blocked        (prerequisite unmet right now: NATO, Solidarity, Star Wars, UN Intervention,
                                 Defectors on US AR, Our Man in Tehran, Kitchen Debates, One Small Step,
                                 Wargames, Special Relationship)
      2: opp_event_safe_for_ops (opponent-associated card whose event is canceled or blocked -> safe free Ops!)
      3: precond_or_bonus_met   (precondition satisfied OR conditional bonus/upgrade active: above gated cards +
                                 Glasnost/Reformer, KAL-007/SK, Terrorism/IHC, Reformer/VP, NORAD/Canada,
                                 Ussuri/China, Arms Race/MilOps, Special Relationship+NATO)
    """
    B = glob.shape[0]
    device = glob.device
    dtype = glob.dtype

    canceled = torch.zeros(B, NUM_CARDS, device=device, dtype=dtype)
    blocked = torch.zeros(B, NUM_CARDS, device=device, dtype=dtype)
    met = torch.zeros(B, NUM_CARDS, device=device, dtype=dtype)

    # Public global state (verified against observation.cpp & constants.hpp)
    i_am_us = glob[:, 61] > 0.5                          # (B,)
    us_vp = torch.where(i_am_us, glob[:, 0], -glob[:, 0])
    defcon_is_2 = (glob[:, 1] > 0.35) & (glob[:, 1] < 0.45)
    my_mil = glob[:, 2]
    opp_mil = glob[:, 3]
    my_space = glob[:, 4]
    opp_space = glob[:, 5]
    us_space = torch.where(i_am_us, my_space, opp_space)
    ussr_space = torch.where(i_am_us, opp_space, my_space)
    turn_ge_8 = glob[:, 6] >= 0.75                       # Late War (turn 8..10)
    phasing_is_me = glob[:, 8] > 0.0
    is_action_round = torch.round(glob[:, 9] * 6.0) == 2.0
    us_holds_china = torch.where(i_am_us, glob[:, 10] > 0.0, glob[:, 10] < 0.0)

    # Persistent effect flags: globals[12 + bit]
    def eff(bit: int) -> torch.Tensor:
        return glob[:, 12 + bit] > 0.5

    nato_active = eff(0)
    marshall_played = eff(3)
    warsaw_played = eff(4)
    quagmire_active = eff(14)
    camp_david_played = eff(24)
    iron_lady_played = eff(25)
    north_sea_oil_played = eff(26)
    reformer_played = eff(28)
    evil_empire_played = eff(30)
    jp2_played = eff(32)
    awacs_played = eff(35)
    ihc_played = eff(36)
    tear_down_played = eff(38)

    # Board control queries (my_ctrl = board[..., 5], opp_ctrl = board[..., 6], is_bg = board[..., 4])
    my_ctrl = board[..., 5] > 0.5    # (B, 84)
    opp_ctrl = board[..., 6] > 0.5   # (B, 84)
    us_ctrl = torch.where(i_am_us.unsqueeze(-1), my_ctrl, opp_ctrl)
    ussr_ctrl = torch.where(i_am_us.unsqueeze(-1), opp_ctrl, my_ctrl)
    is_bg = board[..., 4] > 0.5

    us_ctrl_canada = us_ctrl[:, 0]
    us_ctrl_uk = us_ctrl[:, 1]
    us_ctrl_me = us_ctrl[:, 21:31].any(dim=-1)
    us_ctrl_sk = us_ctrl[:, 44]
    us_bgs = (us_ctrl & is_bg).sum(dim=-1)
    ussr_bgs = (ussr_ctrl & is_bg).sum(dim=-1)
    us_leads_bgs = us_bgs > ussr_bgs

    # Relative card side (+1 my event, -1 opp event, 0 neutral)
    my_sign = torch.where(i_am_us, 1.0, -1.0).to(dtype).unsqueeze(-1)  # (B, 1)
    rel_side = card_side.to(dtype).unsqueeze(0) * my_sign              # (B, 110)
    is_opp_card = rel_side < -0.5

    # UN Intervention check: does MY_HAND contain any opponent-side non-scoring card?
    my_hand = cards[..., SLOT_MY_HAND] > 0.5
    non_scoring = card_is_scoring.to(dtype).unsqueeze(0) < 0.5
    has_opp_card_for_un = (my_hand & is_opp_card & non_scoring).any(dim=-1)

    # --- Dim 0: Permanently / currently canceled events (0-indexed = card_id - 1) ---
    canceled[:, 6 - 1] = 1.0                                      # #6 The China Card (no event)
    canceled[:, 7 - 1] = iron_lady_played.to(dtype)               # #7 Socialist Governments
    canceled[:, 13 - 1] = camp_david_played.to(dtype)             # #13 Arab-Israeli War
    canceled[:, 55 - 1] = tear_down_played.to(dtype)              # #55 Willy Brandt
    canceled[:, 56 - 1] = awacs_played.to(dtype)                  # #56 Muslim Revolution
    canceled[:, 59 - 1] = evil_empire_played.to(dtype)            # #59 Flower Power
    canceled[:, 61 - 1] = north_sea_oil_played.to(dtype)          # #61 OPEC
    canceled[:, 104 - 1] = turn_ge_8.to(dtype)                    # #104 Cambridge Five (not in Late War)

    # --- Dim 1: Precondition unmet right now & Dim 3: Precondition / conditional bonus satisfied ---
    nato_ok = marshall_played | warsaw_played
    solidarity_ok = jp2_played
    star_wars_ok = us_space > (ussr_space + 1e-4)
    un_ok = has_opp_card_for_un
    defectors_blocked = i_am_us & is_action_round & phasing_is_me
    tehran_ok = us_ctrl_me
    kitchen_ok = us_leads_bgs
    one_small_step_ok = (my_space + 1e-4) < opp_space
    wargames_ok = defcon_is_2
    spec_rel_ok = us_ctrl_uk

    blocked[:, 21 - 1] = (~nato_ok).to(dtype)                     # #21 NATO
    blocked[:, 32 - 1] = (~un_ok).to(dtype)                       # #32 UN Intervention
    blocked[:, 48 - 1] = (~kitchen_ok).to(dtype)                  # #48 Kitchen Debates
    blocked[:, 80 - 1] = (~one_small_step_ok).to(dtype)           # #80 One Small Step
    blocked[:, 85 - 1] = (~star_wars_ok).to(dtype)                # #85 Star Wars
    blocked[:, 100 - 1] = (~wargames_ok).to(dtype)                # #100 Wargames
    blocked[:, 101 - 1] = (~solidarity_ok).to(dtype)              # #101 Solidarity
    blocked[:, 103 - 1] = defectors_blocked.to(dtype)             # #103 Defectors
    blocked[:, 105 - 1] = (~spec_rel_ok).to(dtype)                # #105 Special Relationship
    blocked[:, 108 - 1] = (~tehran_ok).to(dtype)                  # #108 Our Man in Tehran

    # Precondition-gated cards when ACTIVE & SATISFIED
    met[:, 21 - 1] = nato_ok.to(dtype)
    met[:, 32 - 1] = un_ok.to(dtype)
    met[:, 48 - 1] = kitchen_ok.to(dtype)
    met[:, 80 - 1] = one_small_step_ok.to(dtype)
    met[:, 85 - 1] = star_wars_ok.to(dtype)
    met[:, 100 - 1] = wargames_ok.to(dtype)
    met[:, 101 - 1] = solidarity_ok.to(dtype)
    met[:, 103 - 1] = (~defectors_blocked).to(dtype)
    met[:, 105 - 1] = (us_ctrl_uk & nato_active).to(dtype)        # #105 full NATO +2 inf +2 VP upgrade
    met[:, 108 - 1] = tehran_ok.to(dtype)

    # Conditional amplifier / upgrade cards when bonus condition is LIVE
    met[:, 39 - 1] = (my_mil > (opp_mil + 1e-4)).to(dtype)        # #39 Arms Race (leading Mil Ops)
    met[:, 76 - 1] = us_holds_china.to(dtype)                     # #76 Ussuri River (US has China -> 4 Asia inf)
    met[:, 87 - 1] = (us_vp < -1e-4).to(dtype)                    # #87 The Reformer (USSR leads VP -> 6 Europe inf)
    met[:, 89 - 1] = us_ctrl_sk.to(dtype)                         # #89 KAL-007 (SK US-ctrl -> free Ops/Realign)
    met[:, 90 - 1] = reformer_played.to(dtype)                    # #90 Glasnost (Reformer played -> free Ops/Realign)
    met[:, 92 - 1] = ihc_played.to(dtype)                         # #92 Terrorism (IHC played -> US discards 2)
    met[:, 106 - 1] = (us_ctrl_canada & (~quagmire_active)).to(dtype)  # #106 NORAD (Canada US-ctrl & no Quagmire)

    # --- Dim 2: Opponent card safe to play for free Operations (canceled OR precondition blocked!) ---
    opp_safe = (is_opp_card & ((canceled > 0.5) | (blocked > 0.5))).to(dtype)

    return torch.stack([canceled, blocked, opp_safe, met], dim=-1)  # (B, 110, 4)


def default_region_scoring_tensor(device: torch.device) -> torch.Tensor:
    return torch.as_tensor(REGION_PRIMARY_SCORING_CARD_IDX, dtype=torch.long, device=device)
