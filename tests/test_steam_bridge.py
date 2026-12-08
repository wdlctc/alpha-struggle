"""Unit & integration tests for the cross-platform Steam Pass & Play vision bridge."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from alpha_struggle.steam_bridge.calibration import (
    CANONICAL_MAP_COORDS,
    DEFAULT_ANCHOR_COUNTRY_IDS,
    SteamLayoutProfile,
    fit_affine_map_points,
)
from alpha_struggle.steam_bridge.perception import ScreenPerceptor, match_card_title, parse_die_rolls_from_text
from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge


def test_affine_map_calibration_84_countries(tmp_path: Path) -> None:
    # Simulate a scaled + shifted Playdek world map projection
    sx, sy, tx, ty = 0.00082, 0.00105, 0.07, 0.12
    anchors = {}
    for cid in DEFAULT_ANCHOR_COUNTRY_IDS:
        cx, cy, _ = CANONICAL_MAP_COORDS[cid]
        anchors[cid] = (cx * sx + tx, cy * sy + ty)

    projected = fit_affine_map_points(anchors)
    assert len(projected) == 84
    for cid, (nx, ny) in anchors.items():
        px, py = projected[str(cid)]
        assert abs(px - nx) < 1e-3
        assert abs(py - ny) < 1e-3

    # Verify arbitrary interior country (e.g., West Germany / Iran) projects accurately
    for test_cid in (10, 20, 40, 60):
        cx, cy, _ = CANONICAL_MAP_COORDS[test_cid]
        exp_x, exp_y = cx * sx + tx, cy * sy + ty
        px, py = projected[str(test_cid)]
        assert abs(px - exp_x) < 1e-3
        assert abs(py - exp_y) < 1e-3

    prof = SteamLayoutProfile(name="test_win")
    prof.apply_anchors(anchors)
    out_file = tmp_path / "layout.json"
    prof.save(out_file)
    loaded = SteamLayoutProfile.load(out_file)
    assert loaded.name == "test_win"
    assert len(loaded.countries) == 84
    assert len(loaded.calibrated_anchors) == 4


def test_card_title_fuzzy_matching_and_die_parsing() -> None:
    m1 = match_card_title("De-Stalinization")
    assert m1 is not None and m1[1] == "De-Stalinization" and m1[2] >= 0.99

    m2 = match_card_title("Midd1e East Scoring")  # simulated OCR typo
    assert m2 is not None and m2[1] == "Middle East Scoring" and m2[2] >= 0.75

    m3 = match_card_title("Marshall Plan")
    assert m3 is not None and m3[1] == "Marshall Plan"

    r_single = parse_die_rolls_from_text(["USSR conducts Coup in Iran", "USSR rolls a 5"], needs_two_dice=False)
    assert r_single.roller_die == 5 and not r_single.needs_human_assist

    r_double = parse_die_rolls_from_text(["Realignment: US rolls 4", "USSR rolls 2"], needs_two_dice=True)
    assert r_double.roller_die == 4 and r_double.opp_die == 2 and not r_double.needs_human_assist

    r_unclear = parse_die_rolls_from_text(["Unrelated banner text"], needs_two_dice=False)
    assert r_unclear.needs_human_assist is True


def test_rapidocr_hand_buttons_and_handoff_on_rendered_frame() -> None:
    perceptor = ScreenPerceptor()
    # Render a realistic 1280x720 dark UI frame with hand cards, buttons, and handoff text
    frame = np.full((720, 1280, 3), (24, 20, 18), dtype=np.uint8)

    # Hand tray cards in bottom region (y in [0.74, 0.99] -> [533, 712])
    cards_to_draw = [
        ("Marshall Plan", 110),
        ("Duck and Cover", 350),
        ("CIA Created", 600),
        ("Fidel", 830),
        ("Korean War", 1010),
    ]
    for title, x in cards_to_draw:
        cv2.rectangle(frame, (x - 10, 560), (x + 190, 700), (45, 55, 75), -1)
        cv2.putText(frame, title, (x, 600), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2, cv2.LINE_AA)

    # Play mode buttons in center dialog
    for label, x in [("Play Event", 350), ("Operations", 560), ("Space Race", 770)]:
        cv2.rectangle(frame, (x - 10, 320), (x + 170, 375), (60, 80, 120), -1)
        cv2.putText(frame, label, (x, 355), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    detected_cards = perceptor.detect_hand_cards(frame, [0.05, 0.74, 0.95, 0.99])
    found_names = {c.name for c in detected_cards}
    assert "Marshall Plan" in found_names
    assert "Duck and Cover" in found_names
    assert "CIA Created" in found_names
    assert "Fidel" in found_names
    assert "Korean War" in found_names

    detected_btns = perceptor.detect_buttons(frame, [0.18, 0.20, 0.82, 0.82])
    assert "play_mode_event" in detected_btns
    assert "play_mode_space" in detected_btns

    # Test Pass & Play handoff frame
    handoff_frame = np.full((720, 1280, 3), (18, 16, 22), dtype=np.uint8)
    cv2.putText(handoff_frame, "USSR Your Turn", (470, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.rectangle(handoff_frame, (540, 370), (740, 430), (50, 120, 60), -1)
    cv2.putText(handoff_frame, "Continue", (575, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    ho = perceptor.detect_handoff(handoff_frame, [0.22, 0.28, 0.78, 0.72])
    assert ho["is_handoff"] is True
    assert ho["prompted_side"] == "USSR"
    assert ho["continue_button"] is not None


def test_shadow_engine_hand_sync_and_forced_die() -> None:
    ckpt = Path(__file__).resolve().parent.parent / "runs" / "h100_v2" / "latest.pt"
    if not ckpt.exists():
        pytest.skip("H100 v2 checkpoint not present locally")

    bridge = ShadowEngineBridge(ckpt, obs_features=4, device="cpu")
    # Sync an arbitrary realistic Turn-1 USSR hand
    custom_ussr = [1, 2, 3, 4, 5, 8, 9, 10]
    res = bridge.sync_observed_hand("USSR", custom_ussr)
    assert res["hand_size"] == 8
    assert sorted(bridge.get_hand_ids("USSR")) == custom_ussr

    # Turn 1 Setup USSR starts with country placement (must decode as ui_intent == 'country', not 'confirm_done')
    first_prop = bridge.propose_action()
    assert first_prop is not None
    assert first_prop.ui_intent == "country"
    assert first_prop.target_country_id is not None

    # Propose & commit several moves without auto-rolling dice; verify forced die injection works whenever ROLL_DIE hits
    die_commits = 0
    for _ in range(45):
        roll_info = bridge.waiting_for_die_roll()
        if roll_info is not None:
            opp_die = 3 if roll_info["needs_two_dice"] else 0
            bridge.commit_die_roll(5, opp_die)
            die_commits += 1
            continue
        prop = bridge.propose_action()
        if prop is None:
            break
        assert prop.side in ("US", "USSR")
        assert len(prop.top_candidates) >= 1
        bridge.commit_action(prop.flat_action_id)

    assert bridge.step_count >= 15
