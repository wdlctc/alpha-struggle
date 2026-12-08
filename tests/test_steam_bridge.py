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
from alpha_struggle.steam_bridge.playdek_ui import (
    classify_playdek_modal,
    detect_defcon_from_top_bar,
    extract_prompt_count,
    find_floating_event_card_xy,
    get_event_candidate_countries,
    is_map_influence_prompt,
    match_event_choice_button,
)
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


def test_playdek_ui_modal_classification_and_event_choices() -> None:
    assert classify_playdek_modal(["DEFCON CHANGE", "Warning: The current DEFCON level is now at:"]) == "defcon_change"
    assert classify_playdek_modal(["OPPONENT'S HAND", "COMECON*", "Nasser*"]) == "view_hand"
    assert classify_playdek_modal(["MILITARY COUP", "RESULT SUMMARY", "Success!"]) == "coup_result"
    assert classify_playdek_modal(["KOREAN WAR", "Result Summary", "Success!"]) == "war_result"
    assert classify_playdek_modal(["INDO-PAKISTANI WAR", "Victory Points", "Place Influence", "Coup Attempt"]) is None
    assert classify_playdek_modal(["SPACE RACE", "Failure!"]) == "space_result"
    assert classify_playdek_modal(["SCORING REGION", "Middle East Scoring", "Total Points"]) == "scoring_result"
    assert classify_playdek_modal(["U.S.S.R. Summary", "NO PRESENCE", "NON BATTLEGROUND", "BATTLEGROUND", "LPOINTS"]) == "scoring_result"
    assert classify_playdek_modal(["REALIGNMENT", "Result Summary", "No Change"]) == "realign_result"
    assert classify_playdek_modal(["OLYMPIC GAMES", "USSR Wins!"]) == "olympic_result"
    assert classify_playdek_modal(["OLYMPIC GAMES", "Participate in Olympic Games?", "OPTIONS", "Participate", "Boycott"]) is None
    assert classify_playdek_modal(["20", "EARLY WAR", "OLYMPIC GAMES", "Player sponsors Olympics. Opponent must participate or boycott."]) is None
    assert classify_playdek_modal(["QUAGMIRE", "Escaped!"]) == "trap_result"
    assert classify_playdek_modal(["Play Your Action Round"]) is None

    # Event branch / DEFCON / Region matching (must skip header question line)
    olympic_btns = [
        ("Participate in Olympic Games?", 0.99, [0.50, 0.24]),
        ("Participate", 0.99, [0.63, 0.42]),
        ("Boycott", 0.99, [0.63, 0.55]),
    ]
    assert match_event_choice_button(olympic_btns, "olympic_participate") == ("Participate", [0.63, 0.42])
    assert match_event_choice_button(olympic_btns, "olympic_boycott") == ("Boycott", [0.63, 0.55])

    summit_btns = [("Improve DEFCON", 0.98, [0.40, 0.40]), ("No Change", 0.98, [0.50, 0.50]), ("Degrade DEFCON", 0.98, [0.60, 0.60])]
    assert match_event_choice_button(summit_btns, "defcon_4", current_defcon=3)[0] == "Improve DEFCON"
    assert match_event_choice_button(summit_btns, "defcon_2", current_defcon=3)[0] == "Degrade DEFCON"
    assert match_event_choice_button(summit_btns, "defcon_3", current_defcon=3)[0] == "No Change"

    region_btns = [("Europe", 0.99, [0.3, 0.4]), ("Asia", 0.99, [0.4, 0.4]), ("Middle East", 0.99, [0.5, 0.4])]
    assert match_event_choice_button(region_btns, "region_middle_east")[0] == "Middle East"


def test_playdek_top_bar_defcon_and_floating_card_detection() -> None:
    # Synthetic 1024x768 frame testing DEFCON 1..5 highlight boxes
    for target_level in range(1, 6):
        frame = np.full((768, 1024, 3), (40, 40, 60), dtype=np.uint8)
        for i in range(5):
            x0 = int((0.605 + i * 0.029) * 1024)
            x1 = int((0.605 + i * 0.029 + 0.026) * 1024)
            if i + 1 == target_level:
                frame[int(0.006 * 768) : int(0.052 * 768), x0:x1] = (20, 20, 220)  # bright red BGR
                frame[int(0.015 * 768) : int(0.042 * 768), x0 + 6 : x1 - 6] = (250, 250, 250)  # white glyph
            else:
                frame[int(0.006 * 768) : int(0.052 * 768), x0:x1] = (40, 40, 95)  # dim maroon
        assert detect_defcon_from_top_bar(frame) == target_level

    # Single floating card -> (0.790, 0.750) at 4:3, (0.7417, 0.750) at 16:10
    dark = np.zeros((768, 1024, 3), dtype=np.uint8)
    assert find_floating_event_card_xy(dark) == (0.790, 0.750)
    dark[int(0.70 * 768) : int(0.79 * 768), int(0.835 * 1024) : int(0.875 * 1024)] = (230, 230, 230)
    assert find_floating_event_card_xy(dark) == (0.842, 0.750)
    dark_16_10 = np.zeros((640, 1024, 3), dtype=np.uint8)
    assert find_floating_event_card_xy(dark_16_10) == (0.7417, 0.750)

    # Opponent-triggered event prompt OCR typos & Game Log Coup die format
    assert is_map_influence_prompt("us ar5:ussr place7lnfluence") is True
    assert extract_prompt_count("us ar5:ussr place7lnfluence") == 7
    assert is_map_influence_prompt("even headline place6moreinfluence") is True
    assert extract_prompt_count("even headline place6moreinfluence") == 6
    assert is_map_influence_prompt("Remove 1 Influence from 3 countries") is True
    assert is_map_influence_prompt("Play Your Action Round") is False

    gl_die = parse_die_rolls_from_text(["Coup(4Ops):", "Target:Iran", "SUCCESS:1[+4-2x2=1]"], needs_two_dice=False)
    assert gl_die.roller_die == 1 and not gl_die.needs_human_assist

    # Marshall Plan (#23) candidates must all be Western Europe with battlegrounds first
    dummy_coords = {str(cid): [0.4, 0.3] for cid in range(84)}
    mp_cands = get_event_candidate_countries(23, dummy_coords)
    assert 7 in mp_cands[:4] and 8 in mp_cands[:4] and 10 in mp_cands[:4]  # W. Germany, France, Italy
    assert 25 not in mp_cands and 14 not in mp_cands  # Iran, East Germany excluded


def test_macos_window_rect_and_cgimage_conversion():
    import platform

    from alpha_struggle.steam_bridge.window_io import WindowRect, _cgimage_to_bgr

    r = WindowRect(x=100, y=128, width=1024, height=640, title="TwilightStruggle", pid=1234, hwnd=5678, title_bar_height=28)
    assert r.norm_to_screen(0.0, 0.0) == (100, 128)
    assert r.norm_to_screen(0.5, 0.5) == (612, 448)

    if platform.system() == "Darwin":
        import Quartz

        # Build a synthetic 64x40 BGRA CGImage with red top 10 rows (title bar) and blue bottom 30 rows (canvas)
        w, h = 64, 40
        buf = bytearray(w * h * 4)
        for y in range(h):
            for x in range(w):
                idx = (y * w + x) * 4
                if y < 10:
                    # BGRA: red = (0, 0, 220, 255)
                    buf[idx : idx + 4] = bytes([0, 0, 220, 255])
                else:
                    # BGRA: blue = (210, 40, 10, 255)
                    buf[idx : idx + 4] = bytes([210, 40, 10, 255])
        cs = Quartz.CGColorSpaceCreateDeviceRGB()
        bitmap_info = Quartz.kCGBitmapByteOrder32Little | Quartz.kCGImageAlphaPremultipliedFirst
        ctx = Quartz.CGBitmapContextCreate(buf, w, h, 8, w * 4, cs, bitmap_info)
        cg_img = Quartz.CGBitmapContextCreateImage(ctx)
        bgr = _cgimage_to_bgr(cg_img, crop_top_frac=10.0 / 40.0)
        assert bgr is not None
        assert bgr.shape == (30, 64, 3)
        assert int(bgr[5, 5, 0]) == 210 and int(bgr[5, 5, 1]) == 40 and int(bgr[5, 5, 2]) == 10


def test_playdek_menu_screen_classification():
    from alpha_struggle.steam_bridge.playdek_menu import classify_playdek_screen

    assert classify_playdek_screen([": OFFLINE GAME LIST", "CREATE GAME", "TUTORIAL", "BACK"]) == "offline_game_list"
    assert classify_playdek_screen([": OFFLINE CREATE GA", "Standard Game", "Influence Handicap", "START GAME"]) == "create_game"
    assert classify_playdek_screen(["PAUSED", "TWILIGHT STRUGGLE", "FORFEIT GAME", "EXIT GAME", "RESUME GAME"]) == "paused"
    assert classify_playdek_screen(["PAUSED", "Are you sure you wish to FORFEIT this game?", "CANCEL", "CONFIRM"]) == "forfeit_confirm"
    assert classify_playdek_screen(["PLAY OFFLINE", "PLAY ONLINE", "OPTIONS", "CREDITS"]) == "main_menu"
    assert classify_playdek_screen(["NEXT PROJECT:", "Place 7 Influence", "PLAYER HAND", "Game Log"]) == "in_game"
    # Card preview text containing "Final Scoring" / "Victory" during a live turn must NOT trigger game_over
    assert classify_playdek_screen(["Waiting for Opponent to decide.", "EARLY WAR", "INFLUENCE", "FORMOSAN RESOLUTION*", "Final Scoring"]) == "in_game"
    assert classify_playdek_screen(["US VICTORY!", "20 Victory Points", "MAIN MENU"]) == "game_over"




