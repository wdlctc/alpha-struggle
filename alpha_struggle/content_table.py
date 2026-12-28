"""AlphaDefect-style static entity content tables for Twilight Struggle.

In AlphaDefect (arXiv:2611.31076, Section 2.2), every entity carries both a learned ID
embedding and a learned linear projection of a fixed row from a static content table
extracted from the game data. This gives immediate structural generalization across
similar cards and countries (e.g., scoring cards, war cards, battlegrounds, regions).
"""

from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .engine_loader import DEEPSTRUGGLE_ROOT

NUM_COUNTRIES = 84
NUM_CARDS = 110
NUM_REGIONS = 6

# Region order matches ts::Region in engine/include/ts/types.hpp
REGION_NAMES = (
    "Europe",
    "Asia",
    "Middle East",
    "Africa",
    "Central America",
    "South America",
)
REGION_NAME_TO_ID = {name: i for i, name in enumerate(REGION_NAMES)}

# Scoring card IDs (1-indexed) mapped to region ID (0..5), plus SE Asia (Asia=1)
SCORING_CARD_TO_REGION: dict[int, int] = {
    1: 1,   # Asia Scoring -> Asia
    2: 0,   # Europe Scoring -> Europe
    3: 2,   # Middle East Scoring -> Middle East
    37: 4,  # Central America Scoring -> Central America
    38: 1,  # Southeast Asia Scoring -> Asia
    79: 3,  # Africa Scoring -> Africa
    81: 5,  # South America Scoring -> South America
}

# Primary regional scoring card per region (0..5) -> 0-indexed card slot
REGION_PRIMARY_SCORING_CARD_IDX = np.array([1, 0, 2, 78, 36, 80], dtype=np.int64)

# OPEC oil countries (country IDs from constants.hpp)
OPEC_COUNTRIES = frozenset({29, 25, 30, 28, 24, 27, 77})  # Egypt, Iran, Libya, Saudi, Iraq, Gulf, Venezuela
MUSLIM_REV_COUNTRIES = frozenset({51, 25, 24, 29, 30, 28, 22, 26})

# Engine-verified core DEFCON-suicide card sets (1-indexed card IDs, verified against rules/cards.json & events/*.cpp)
# 1. Mandatory unconditional -1 DEFCON events (immediate DEFCON-1 loss if triggered at DEFCON 2)
MANDATORY_DEFCON_DROP_CARDS = frozenset({
    4,   # Duck and Cover (US 3op Early)
    50,  # "We Will Bury You" (USSR 4op Mid)
    89,  # Soviets Shoot Down KAL-007 (US 4op Late)
})
# 2. Classic Twilight Struggle indirect DEFCON-suicide traps (opponent conducts ops/coup or triggers
# a DEFCON-degrading event during the phasing player's Action Round)
INDIRECT_DEFCON_SUICIDE_CARDS = frozenset({
    5,   # Five Year Plan (US 3op: USSR random discard triggers US event)
    26,  # CIA Created (US 1op: US conducts 1-Op coup on USSR AR)
    49,  # Missile Envy (Neutral 2op: forces play/exchange of opponent's highest-Op card)
    62,  # "Lone Gunman" (USSR 1op: USSR conducts 1-Op coup on US AR)
    67,  # Grain Sales to Soviets (US 2op: US plays USSR card or conducts 2-Op coup on USSR AR)
    85,  # Star Wars (US 2op: US replays any discarded event incl. DEFCON degraders on USSR AR)
    91,  # Ortega Elected in Nicaragua (USSR 2op: USSR free coup adjacent to Nicaragua incl. Cuba BG)
})

CARD_DEFCON_STATIC_NAMES = (
    "mandatory_defcon_drop",
    "indirect_defcon_suicide",
)


@dataclass(frozen=True)
class StaticContentTables:
    """Static metadata & content matrices aligned with engine entity indices."""

    country_table: np.ndarray        # (84, C_country) float32
    card_table: np.ndarray           # (110, C_card) float32
    country_region: np.ndarray       # (84,) int64 in [0..5]
    country_stability: np.ndarray    # (84,) float32
    country_battleground: np.ndarray # (84,) float32 (0/1)
    adjacency: np.ndarray            # (84, 84) float32 (0/1)
    card_ops: np.ndarray             # (110,) float32
    card_is_scoring: np.ndarray      # (110,) float32 (0/1)
    card_side: np.ndarray            # (110,) int64 (+1 US, -1 USSR, 0 Neutral)
    country_feature_names: tuple[str, ...]
    card_feature_names: tuple[str, ...]
    card_defcon_static: np.ndarray   # (110, 2) float32
    card_defcon_static_names: tuple[str, ...] = CARD_DEFCON_STATIC_NAMES
    true_adjacency: np.ndarray = field(
        default_factory=lambda: np.zeros((NUM_COUNTRIES, NUM_COUNTRIES), dtype=np.float32)
    )
    country_hop_dist: np.ndarray = field(
        default_factory=lambda: np.full((NUM_COUNTRIES, NUM_COUNTRIES), 3, dtype=np.int64)
    )


def _all_pairs_clipped_hops(adj_lists: list[list[int]], n: int, max_hop: int = 3) -> np.ndarray:
    """Compute exact all-pairs shortest-path hop distance matrix `(n, n)` int64 clipped to `[0..max_hop]`."""
    dist = np.full((n, n), max_hop, dtype=np.int64)
    for src in range(n):
        dist[src, src] = 0
        q: deque[int] = deque([src])
        while q:
            u = q.popleft()
            du = int(dist[src, u])
            if du >= max_hop - 1:
                continue
            nd = du + 1
            for v in adj_lists[u]:
                if dist[src, v] > nd:
                    dist[src, v] = nd
                    q.append(v)
    return dist


def _shortest_hops(adj: list[list[int]], seeds: list[int], n: int) -> np.ndarray:
    dist = np.full(n, 8.0, dtype=np.float32)
    q: deque[int] = deque()
    for s in seeds:
        dist[s] = 1.0
        q.append(s)
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] > dist[u] + 1.0:
                dist[v] = dist[u] + 1.0
                q.append(v)
    return dist


def build_static_content_tables(
    rules_dir: Path | None = None,
    use_fixed_adjacency: bool = False,
) -> StaticContentTables:
    """Build deterministic static content tables from `rules/map.json` and `rules/cards.json`.

    Args:
        rules_dir: Optional directory containing `map.json` and `cards.json`.
        use_fixed_adjacency: When False (default, v1-v7 backward compatibility), preserves legacy
            `neighbors` key behavior so v1-v7 static `country_table` stays bit-exact. When True
            (v8 / `feature_version >= 2`), reads `neighbours` (restoring all 224 directed borders,
            `degree_norm`, `bg_neighbors_norm`, `us_hop_inv`, and `ussr_hop_inv`).
            Regardless of this flag, `true_adjacency` (224 nonzeros) and `country_hop_dist`
            `(84, 84) int64` clipped to `{0, 1, 2, 3}` are always computed from the true map graph.
    """
    rdir = rules_dir or (DEEPSTRUGGLE_ROOT / "rules")
    with (rdir / "map.json").open("r", encoding="utf-8") as f:
        map_data = json.load(f)
    with (rdir / "cards.json").open("r", encoding="utf-8") as f:
        cards_data = json.load(f)

    # Parse countries from map.json
    countries_raw = map_data["countries"]
    if isinstance(countries_raw, dict):
        # dict keyed by name or id
        countries_list = sorted(countries_raw.values(), key=lambda c: int(c["id"]))
    else:
        countries_list = sorted(countries_raw, key=lambda c: int(c["id"]))
    assert len(countries_list) == NUM_COUNTRIES, f"Expected 84 countries, got {len(countries_list)}"

    name_to_id = {c["name"]: int(c["id"]) for c in countries_list}

    # Subregion sets from map.json
    we_names = set(map_data["regions"]["Europe"]["subregions"].get("Western Europe", []))
    ee_names = set(map_data["regions"]["Europe"]["subregions"].get("Eastern Europe", []))
    sea_names = set(map_data["regions"]["Asia"]["subregions"].get("Southeast Asia", []))

    adj_mat = np.zeros((NUM_COUNTRIES, NUM_COUNTRIES), dtype=np.float32)
    adj_lists: list[list[int]] = [[] for _ in range(NUM_COUNTRIES)]
    true_adj_mat = np.zeros((NUM_COUNTRIES, NUM_COUNTRIES), dtype=np.float32)
    true_adj_lists: list[list[int]] = [[] for _ in range(NUM_COUNTRIES)]
    us_adj_ids: list[int] = []
    ussr_adj_ids: list[int] = []
    country_region = np.zeros(NUM_COUNTRIES, dtype=np.int64)
    country_stability = np.zeros(NUM_COUNTRIES, dtype=np.float32)
    country_bg = np.zeros(NUM_COUNTRIES, dtype=np.float32)

    for c in countries_list:
        cid = int(c["id"])
        country_stability[cid] = float(c["stability"])
        country_bg[cid] = 1.0 if c.get("battleground", False) else 0.0
        reg = c["region"]
        country_region[cid] = int(reg) if isinstance(reg, int) else REGION_NAME_TO_ID[reg]
        sp_adj = str(c.get("superpower_adjacent") or "").upper()

        # Always populate true adjacency from 'neighbours' (or 'neighbors')
        for nb in (c.get("neighbours") or c.get("neighbors") or []):
            if isinstance(nb, int):
                if 0 <= nb < NUM_COUNTRIES:
                    true_adj_mat[cid, nb] = 1.0
                    true_adj_lists[cid].append(nb)
            else:
                if nb in name_to_id:
                    nid = name_to_id[nb]
                    true_adj_mat[cid, nid] = 1.0
                    true_adj_lists[cid].append(nid)
                elif use_fixed_adjacency and nb.upper() in ("USA", "US"):
                    sp_adj = "USA"
                elif use_fixed_adjacency and nb.upper() == "USSR":
                    sp_adj = "USSR"

        if use_fixed_adjacency:
            adj_mat[cid] = true_adj_mat[cid]
        else:
            for nb in c.get("neighbors", []):
                if isinstance(nb, int):
                    if 0 <= nb < NUM_COUNTRIES:
                        adj_mat[cid, nb] = 1.0
                        adj_lists[cid].append(nb)
                else:
                    if nb in name_to_id:
                        nid = name_to_id[nb]
                        adj_mat[cid, nid] = 1.0
                        adj_lists[cid].append(nid)
                    elif nb.upper() in ("USA", "US"):
                        sp_adj = "USA"
                    elif nb.upper() == "USSR":
                        sp_adj = "USSR"

        if sp_adj in ("USA", "US"):
            us_adj_ids.append(cid)
        elif sp_adj == "USSR":
            ussr_adj_ids.append(cid)

    # Ensure symmetry for both true_adjacency and active adjacency
    true_adj_mat = np.maximum(true_adj_mat, true_adj_mat.T)
    for i in range(NUM_COUNTRIES):
        true_adj_lists[i] = np.flatnonzero(true_adj_mat[i] > 0).tolist()
    country_hop_dist = _all_pairs_clipped_hops(true_adj_lists, NUM_COUNTRIES, max_hop=3)

    adj_mat = np.maximum(adj_mat, adj_mat.T)
    for i in range(NUM_COUNTRIES):
        adj_lists[i] = np.flatnonzero(adj_mat[i] > 0).tolist()

    us_hops = _shortest_hops(adj_lists, us_adj_ids, NUM_COUNTRIES)
    ussr_hops = _shortest_hops(adj_lists, ussr_adj_ids, NUM_COUNTRIES)

    country_feature_names = (
        "stability_norm",
        "battleground",
        "region_europe",
        "region_asia",
        "region_middle_east",
        "region_africa",
        "region_central_america",
        "region_south_america",
        "in_west_europe",
        "in_east_europe",
        "in_se_asia",
        "adj_us",
        "adj_ussr",
        "degree_norm",
        "bg_neighbors_norm",
        "us_hop_inv",
        "ussr_hop_inv",
        "is_opec",
        "is_muslim_rev_target",
        "is_2stab_bg",
    )
    country_table = np.zeros((NUM_COUNTRIES, len(country_feature_names)), dtype=np.float32)
    for c in countries_list:
        cid = int(c["id"])
        cname = c["name"]
        row = country_table[cid]
        row[0] = country_stability[cid] / 5.0
        row[1] = country_bg[cid]
        row[2 + country_region[cid]] = 1.0
        row[8] = 1.0 if cname in we_names else 0.0
        row[9] = 1.0 if cname in ee_names else 0.0
        row[10] = 1.0 if cname in sea_names else 0.0
        row[11] = 1.0 if cid in us_adj_ids else 0.0
        row[12] = 1.0 if cid in ussr_adj_ids else 0.0
        deg = float(adj_mat[cid].sum())
        bg_deg = float((adj_mat[cid] * country_bg).sum())
        row[13] = deg / 8.0
        row[14] = bg_deg / 4.0
        row[15] = 1.0 / us_hops[cid]
        row[16] = 1.0 / ussr_hops[cid]
        row[17] = 1.0 if cid in OPEC_COUNTRIES else 0.0
        row[18] = 1.0 if cid in MUSLIM_REV_COUNTRIES else 0.0
        row[19] = 1.0 if (country_bg[cid] > 0.5 and country_stability[cid] <= 2.0) else 0.0

    # Parse 110 cards from cards.json
    cards_sorted = sorted(cards_data, key=lambda c: int(c["id"]))
    assert len(cards_sorted) == NUM_CARDS, f"Expected 110 cards, got {len(cards_sorted)}"

    card_feature_names = (
        "ops_norm",
        "ops_is_0",
        "ops_is_1",
        "ops_is_2",
        "ops_is_3",
        "ops_is_4",
        "side_us",
        "side_ussr",
        "side_neutral",
        "era_early",
        "era_mid",
        "era_late",
        "one_time",
        "is_scoring",
        "tag_defcon",
        "tag_vp",
        "tag_add_influence",
        "tag_remove_influence",
        "tag_coup",
        "tag_realign",
        "tag_war_roll",
        "tag_discard_or_hand",
        "tag_space_race",
        "tag_mil_ops",
        "tag_persistent_or_cancel",
        "tag_europe",
        "tag_asia",
        "tag_middle_east",
        "tag_africa",
        "tag_central_america",
        "tag_south_america",
    )
    card_table = np.zeros((NUM_CARDS, len(card_feature_names)), dtype=np.float32)
    card_defcon_static = np.zeros((NUM_CARDS, len(CARD_DEFCON_STATIC_NAMES)), dtype=np.float32)
    card_ops = np.zeros(NUM_CARDS, dtype=np.float32)
    card_is_scoring = np.zeros(NUM_CARDS, dtype=np.float32)
    card_side = np.zeros(NUM_CARDS, dtype=np.int64)

    for c in cards_sorted:
        cid = int(c["id"])
        idx = cid - 1
        card_defcon_static[idx, 0] = 1.0 if cid in MANDATORY_DEFCON_DROP_CARDS else 0.0
        card_defcon_static[idx, 1] = 1.0 if cid in INDIRECT_DEFCON_SUICIDE_CARDS else 0.0
        ops = int(c["ops"])
        side = str(c["side"]).lower()
        age = str(c.get("age", "early war")).lower()
        desc = f"{c.get('name', '')} {c.get('description', '')}".lower()
        is_scoring = cid in SCORING_CARD_TO_REGION or "may not be held" in desc

        card_ops[idx] = float(ops)
        card_is_scoring[idx] = 1.0 if is_scoring else 0.0
        card_side[idx] = 1 if side == "us" else (-1 if side == "ussr" else 0)

        row = card_table[idx]
        row[0] = ops / 4.0
        if 0 <= ops <= 4:
            row[1 + ops] = 1.0
        row[6] = 1.0 if side == "us" else 0.0
        row[7] = 1.0 if side == "ussr" else 0.0
        row[8] = 1.0 if side not in ("us", "ussr") else 0.0
        row[9] = 1.0 if "early" in age else 0.0
        row[10] = 1.0 if "mid" in age else 0.0
        row[11] = 1.0 if "late" in age else 0.0
        row[12] = 1.0 if c.get("one_time", False) else 0.0
        row[13] = 1.0 if is_scoring else 0.0

        row[14] = 1.0 if "defcon" in desc else 0.0
        row[15] = 1.0 if re.search(r"\bvp\b|victory point", desc) else 0.0
        row[16] = 1.0 if ("add " in desc or "adds " in desc or "sufficient influence" in desc) else 0.0
        row[17] = 1.0 if ("remove " in desc or "removes " in desc or "replaces all" in desc) else 0.0
        row[18] = 1.0 if "coup" in desc else 0.0
        row[19] = 1.0 if "realign" in desc else 0.0
        row[20] = 1.0 if ("roll a die" in desc or "war" in c.get("name", "").lower()) else 0.0
        row[21] = 1.0 if ("discard" in desc or "hand" in desc or "reveal" in desc) else 0.0
        row[22] = 1.0 if "space race" in desc else 0.0
        row[23] = 1.0 if "military operations" in desc else 0.0
        row[24] = 1.0 if ("remainder of the turn" in desc or "cannot be used after" in desc or "cancels" in desc) else 0.0
        row[25] = 1.0 if ("europe" in desc or "germany" in desc or "france" in desc or "poland" in desc) else 0.0
        row[26] = 1.0 if ("asia" in desc or "korea" in desc or "vietnam" in desc or "japan" in desc or "taiwan" in desc) else 0.0
        row[27] = 1.0 if ("middle east" in desc or "israel" in desc or "iran" in desc or "egypt" in desc or "saudi" in desc) else 0.0
        row[28] = 1.0 if ("africa" in desc or "angola" in desc or "zaire" in desc or "nigeria" in desc) else 0.0
        row[29] = 1.0 if ("central america" in desc or "cuba" in desc or "panama" in desc or "nicaragua" in desc or "mexico" in desc) else 0.0
        row[30] = 1.0 if ("south america" in desc or "chile" in desc or "brazil" in desc or "venezuela" in desc) else 0.0

    return StaticContentTables(
        country_table=country_table,
        card_table=card_table,
        country_region=country_region,
        country_stability=country_stability,
        country_battleground=country_bg,
        adjacency=adj_mat,
        card_ops=card_ops,
        card_is_scoring=card_is_scoring,
        card_side=card_side,
        country_feature_names=country_feature_names,
        card_feature_names=card_feature_names,
        card_defcon_static=card_defcon_static,
        true_adjacency=true_adj_mat,
        country_hop_dist=country_hop_dist,
    )
