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
    assert classify_playdek_modal(["TURN & ACTION TRACK", "CURRENT TURN: 03"]) == "turn_summary"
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
    sp_die = parse_die_rolls_from_text(["Space Race(2Ops):", "Dieroll:1--Success!(Needed", "4orless)"], needs_two_dice=False)
    assert sp_die.roller_die == 1 and not sp_die.needs_human_assist
    war_die = parse_die_rolls_from_text(["Event:KoreanWar*", "DEFEAT:1(-1)<4"], needs_two_dice=False)
    assert war_die.roller_die == 1 and not war_die.needs_human_assist
    # Rules text "Roll 1-3" must NOT be mistaken for an actual rolled die
    rule_die = parse_die_rolls_from_text(["NEXT PROJECT:", "2 OPS: Roll 1-3"], needs_two_dice=False)
    assert rule_die.roller_die is None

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
    assert classify_playdek_screen(["USSR", "AR6:USSR", "WaitingforOpponenttodecide.", "EARLY", "EVENT", "KOREANWAR*", "NorthKorea invades SouthKorea.", "USSR wins"]) == "in_game"
    assert classify_playdek_screen(["US", "AR3:USSR", "OLYMPIC", "GAMES", "USSR Gains2VP", "RESOLVING CARD:", "RESULT", "OLYMPIC", "GAMES", "USSR WINS!"]) == "in_game"
    assert classify_playdek_screen(["US VICTORY!", "20 Victory Points", "MAIN MENU"]) == "game_over"
    assert classify_playdek_screen(["GAME RESULTS:", "AI Player has overwhelmingly crushed", "The Game was Ended by DEFCON 1!", "PLAYER HAND"]) == "game_over"


def test_active_effect_icon_parsing_and_sync():
    from alpha_struggle.steam_bridge.playdek_ui import detect_active_effect_icon_slots, parse_effect_card_popup
    from scripts.play_vs_steam_ai import _normalize_gamelog_digits

    assert parse_effect_card_popup(["27", "EARLY WAR", "US/JAPAN MUTUAL", "DEFENSE PACT*"]) == 27
    assert parse_effect_card_popup(["35", "EARLYWAR", "FORMOSAN", "RESOLUTION*"]) == 35
    assert parse_effect_card_popup(["16", "EARLYWAR", "WARSAWPACT", "FORMED*"]) == 16
    assert parse_effect_card_popup(["25", "EARLY WAR", "CONTAINMENT*", "All Operations values of cards played by US"]) == 25
    assert parse_effect_card_popup(["31", "EARLY WAR", "RED SCARE/PURGE"]) == 31
    # Non-effect cards (e.g. map labels or rules text mentions like Middle East Scoring / The China Card) must return None
    assert parse_effect_card_popup(["Middle East Scoring", "Middle East"]) is None
    assert parse_effect_card_popup(["6", "THE CHINA CARD"]) is None

    assert _normalize_gamelog_digits("turn2ussrars") == "turn2ussrar5"
    assert _normalize_gamelog_digits("turn3ussrari") == "turn3ussrar1"
    assert _normalize_gamelog_digits("turn2ussrar3") == "turn2ussrar3"

    # Synthetic 1024x640 frame with 2 left-side dashed active-effect icons
    frame = np.full((640, 1024, 3), (45, 50, 65), dtype=np.uint8)
    for i in range(2):
        xc = 0.0165 + i * 0.0285
        yc = 0.135
        x0, x1 = int((xc - 0.0135) * 1024), int((xc + 0.0135) * 1024)
        y0, y1 = int((yc - 0.022) * 640), int((yc + 0.022) * 640)
        # Dashed white border + bright interior pattern
        frame[y0 : y0 + 2, x0:x1:2] = (240, 240, 240)
        frame[y1 - 2 : y1, x0:x1:2] = (240, 240, 240)
        frame[y0:y1:2, x0 : x0 + 2] = (240, 240, 240)
        frame[y0:y1:2, x1 - 2 : x1] = (240, 240, 240)
        frame[y0 + 5 : y1 - 5, x0 + 5 + i * 2 : x1 - 5] = (230, 230, 230)
    # Also add 1 Row-1 (turn-long) icon at y=0.181 (solid blue border + crisp white glyph)
    xc1, yc1 = 0.0165, 0.181
    x0, x1 = int((xc1 - 0.0135) * 1024), int((xc1 + 0.0135) * 1024)
    y0, y1 = int((yc1 - 0.022) * 640), int((yc1 + 0.022) * 640)
    frame[y0:y1, x0:x1] = (145, 95, 65)
    frame[y0 + 5 : y1 - 5, x0 + 6 : x1 - 6 : 2] = (240, 240, 240)
    slots = detect_active_effect_icon_slots(frame)
    assert len(slots) == 3
    assert slots[0]["side"] == "left" and slots[0]["row"] == 0 and slots[0]["slot"] == 0
    assert slots[1]["side"] == "left" and slots[1]["row"] == 0 and slots[1]["slot"] == 1
    assert slots[2]["side"] == "left" and slots[2]["row"] == 1 and slots[2]["slot"] == 0
    assert len({s["sig"] for s in slots}) == 3

    # Verify ShadowEngineBridge.sync_active_effects sets & clears CONTAINMENT_ACTIVE cleanly
    from alpha_struggle.engine_loader import load_ts_engine
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge

    ts = load_ts_engine()
    bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
    bridge.state = ts.GameState()
    ts.Engine.init_game(bridge.state, 42)
    bridge.autosave_path = None
    res_on = bridge.sync_active_effects([25, 27, 35, 16])
    assert "CONTAINMENT_ACTIVE" in res_on["active_effects"]
    assert "US_JAPAN_PACT_ACTIVE" in res_on["active_effects"]
    assert "FORMOSAN_RESOLUTION_ACTIVE" in res_on["active_effects"]
    assert "WARSAW_PACT_PLAYED" in res_on["active_effects"]
    # When Containment expires at turn end (no longer in icon tray), clear_missing clears it while keeping US/Japan!
    res_off = bridge.sync_active_effects([27, 35, 16], clear_missing=True)
    assert "CONTAINMENT_ACTIVE" not in res_off["active_effects"]
    assert "CONTAINMENT_ACTIVE" in res_off["cleared"]
    assert "US_JAPAN_PACT_ACTIVE" in res_off["active_effects"]


def test_continue_btn_hue_filter_and_import_board_state_preservation():
    from alpha_struggle.engine_loader import load_ts_engine
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge
    from scripts.auto_play_steam import _has_colored_continue_btn
    from scripts.import_steam_state import _strip_tile_border_bars

    # 1. Australia's orange/tan landmass (BGR ~(40, 125, 180), H≈18) must NOT false-trigger Continue button
    aus_frame = np.full((640, 1024, 3), (40, 125, 180), dtype=np.uint8)
    assert _has_colored_continue_btn(aus_frame) is False
    # Royal-blue Continue banner (BGR ~(210, 95, 25)) -> True
    blue_frame = aus_frame.copy()
    blue_frame[int(0.705 * 640) : int(0.740 * 640), int(0.86 * 1024) : int(0.98 * 1024)] = (210, 95, 25)
    assert _has_colored_continue_btn(blue_frame) is True
    # Crimson-red Continue banner (BGR ~(25, 25, 210)) -> True
    red_frame = aus_frame.copy()
    red_frame[int(0.705 * 640) : int(0.740 * 640), int(0.86 * 1024) : int(0.98 * 1024)] = (25, 25, 210)
    assert _has_colored_continue_btn(red_frame) is True

    # 2. Tile border-bar stripping removes a left divider bar while preserving a centered glyph
    bw = np.full((64, 68), 255, dtype=np.uint8)
    bw[2:62, 0:6] = 0       # left box divider bar
    bw[14:50, 26:46] = 0    # centered digit glyph
    cleaned = _strip_tile_border_bars(bw)
    assert int((cleaned[2:62, 0:6] < 128).sum()) == 0
    assert int((cleaned[14:50, 26:46] < 128).sum()) == 36 * 20

    # 3. import_board_state preserves discard/removed piles, space track, and permanent flags across turns
    ts = load_ts_engine()
    bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
    bridge.state = ts.GameState()
    ts.Engine.init_game(bridge.state, 99)
    bridge.autosave_path = None
    bridge.macro_influence = False
    bridge.model_update = 0
    bridge.model_label = "test"
    bridge.backend_kind = "test"
    bridge.device = "cpu"
    bridge.use_mcts = False
    bridge.step_count = 0
    bridge.history = []
    bridge.synced_turns = {"US": 0, "USSR": 0}

    bridge.state.turn = 8
    bridge.state.us_space_track = 4
    bridge.state.ussr_space_track = 2
    bridge.state.us_mil_ops = 3
    bridge.state.set_flag(ts.EffectBits.NATO_ACTIVE)
    bridge.state.set_flag(ts.EffectBits.US_JAPAN_PACT_ACTIVE)
    bridge.state.set_flag(ts.EffectBits.CONTAINMENT_ACTIVE)
    bridge.state.set_flag(ts.EffectBits.PURGE_US_ACTIVE)
    bridge.state.set_card_location(23, ts.CardLocation.REMOVED_FROM_GAME)
    bridge.state.set_card_location(31, ts.CardLocation.DISCARD_PILE)
    bridge.state.set_country(7, 4, 0)  # West Germany 4/0

    # Re-import within same turn with darkened modal (<8 countries) -> preserves 84 countries, mil_ops, turn-local flags, discard/removed
    bridge.import_board_state({"turn": 8, "ar": 3, "phase": "ACTION_ROUND", "decision_player": "US", "vp": 2, "defcon": 2, "countries": {"23": [1, 0]}, "us_hand": [25]})
    assert int(bridge.state.us_mil_ops) == 3
    assert int(bridge.state.us_space_track) == 4
    assert bridge.state.has_flag(ts.EffectBits.CONTAINMENT_ACTIVE)
    assert bridge.state.has_flag(ts.EffectBits.NATO_ACTIVE)
    assert bridge.state.get_card_location(23) == ts.CardLocation.REMOVED_FROM_GAME
    assert bridge.state.get_card_location(31) == ts.CardLocation.DISCARD_PILE
    assert int(bridge.state.to_save_dict()["us_influence"][7]) == 4

    # Re-import across turn boundary T8 -> T9 -> keeps permanent flags, space track, discard/removed; clears turn-local flags & mil_ops
    bridge.import_board_state({"turn": 9, "ar": 0, "phase": "HEADLINE", "decision_player": "US", "vp": 2, "defcon": 3, "countries": {}, "us_hand": [31]})
    assert int(bridge.state.us_mil_ops) == 0
    assert int(bridge.state.us_space_track) == 4
    assert int(bridge.state.ussr_space_track) == 2
    assert bridge.state.has_flag(ts.EffectBits.NATO_ACTIVE)
    assert bridge.state.has_flag(ts.EffectBits.US_JAPAN_PACT_ACTIVE)
    assert not bridge.state.has_flag(ts.EffectBits.CONTAINMENT_ACTIVE)
    assert not bridge.state.has_flag(ts.EffectBits.PURGE_US_ACTIVE)
    assert bridge.state.get_card_location(23) == ts.CardLocation.REMOVED_FROM_GAME
    # Card #31 entered observed US hand on T9 -> must be in US hand, not stuck in DISCARD_PILE
    assert 31 in bridge.get_hand_ids("US")
    # summary() exposes non-zero countries for OCR-miss preservation during Pre-AR board alignment
    assert bridge.summary()["countries"]["7"] == [4, 0]


def test_board_ocr_miss_preserves_overprotected_shadow_influence(monkeypatch):
    import scripts.import_steam_state as iss

    # Synthetic 640x1024 frame with a royal-blue US-controlled tile at Thailand (#36, stab=2, pos=(0.783, 0.499))
    frame = np.full((640, 1024, 3), (60, 80, 90), dtype=np.uint8)
    nx, ny = 0.783, 0.499
    px, py = int(nx * 1024), int(ny * 640)
    # US left half-box: royal blue background + small white glyph blob (controlled US tile)
    frame[py - 2 : py + 14, px - 18 : px - 1] = (200, 90, 30)
    frame[py + 2 : py + 10, px - 12 : px - 6] = (240, 240, 240)

    # Simulate digit OCR returning None on the tile
    monkeypatch.setattr(iss, "_ocr_tile_digit", lambda *args, **kwargs: None)
    monkeypatch.setattr(iss, "detect_camera_dy", lambda *args, **kwargs: 0.0)

    # 1. With existing_board={36: (3, 0)}, OCR miss MUST preserve overprotected 3/0 instead of downgrading to stab=2!
    out = iss.read_board_countries_from_frame(None, frame, {"36": [nx, ny]}, existing_board={36: (3, 0)})
    assert out[36] == (3, 0)

    # 2. If tile disappears (empty ocean), it MUST drop to (0, 0) even with existing_board={36: (3, 0)}
    empty = np.full((640, 1024, 3), (60, 80, 90), dtype=np.uint8)
    out_empty = iss.read_board_countries_from_frame(None, empty, {"36": [nx, ny]}, existing_board={36: (3, 0)})
    assert out_empty[36] == (0, 0)

    # 3. If tile turns uncontrolled (white box + blue ink) while existing_board had 4/0, invariant clamps to stab-1 = 1/0
    unctrl = np.full((640, 1024, 3), (60, 80, 90), dtype=np.uint8)
    unctrl[py - 2 : py + 14, px - 18 : px - 1] = (235, 235, 235)
    unctrl[py + 2 : py + 10, px - 12 : px - 8] = (200, 90, 30)
    out_unctrl = iss.read_board_countries_from_frame(None, unctrl, {"36": [nx, ny]}, existing_board={36: (4, 0)})
    assert out_unctrl[36] == (1, 0)


def test_mac_layout_recalibrated_and_rec_only_before_trim():
    import json
    from pathlib import Path
    import scripts.import_steam_state as iss

    # 1. All 84 countries present in configs/steam_layout_mac.json with box-aligned coordinates
    cal = json.loads((Path(__file__).resolve().parent.parent / "configs" / "steam_layout_mac.json").read_text())
    countries = cal["countries"]
    assert set(countries.keys()) == {str(i) for i in range(84)}
    # Thailand (#36) & Vietnam (#37) were previously +10px too low (~0.499), cutting off the top of the tile
    assert abs(countries["36"][1] - 0.4828) < 0.004
    assert abs(countries["37"][1] - 0.4828) < 0.004
    # UK (#1), France (#8), Lebanon (#21), Japan (#45), Mexico (#64), Argentina (#82)
    assert abs(countries["1"][0] - 0.3584) < 0.004
    assert abs(countries["8"][1] - 0.2297) < 0.004
    assert abs(countries["21"][0] - 0.5381) < 0.004
    assert abs(countries["45"][0] - 0.9160) < 0.004
    assert abs(countries["64"][0] - 0.0781) < 0.004
    assert abs(countries["82"][1] - 0.8078) < 0.006

    # 2. _ocr_tile_digit MUST try rec-only on un-trimmed bw_clean BEFORE inner[:, 2:-2] horizontal trim
    #    (so wide single digits like '9' that det skips are not sliced into '1' by horizontal trimming).
    calls: list[str] = []

    class FakeOCR:
        def __call__(self, img, use_det=True, use_cls=True, use_rec=True):
            if use_det:
                calls.append(f"det:{img.shape[1]}")
                # Simulate det skipping full-width '9' (width ~108) while misreading trimmed crop (width ~92) as '1'
                if img.shape[1] < 100:
                    return ([[[[0, 0], [10, 0], [10, 10], [0, 10]], "1", 0.90]], [0.01])
                return (None, None)
            calls.append("rec_only")
            return ([["9", 0.99]], [0.01])

    class FakePerceptor:
        def _get_ocr(self):
            return FakeOCR()

    patch = np.full((18, 19, 3), (200, 90, 30), dtype=np.uint8)
    patch[3:15, 5:14] = (245, 245, 245)  # white digit blob on royal-blue US controlled tile
    val = iss._ocr_tile_digit(FakePerceptor(), patch, "US", is_controlled=True)
    assert val == 9
    assert calls[0] == "rec_only"


def test_ussr_gamelog_event_vs_influence_classification():
    # Pure USSR/Neutral events that place influence (no 'Place Influence') must classify as 'event', not 'influence'
    def classify(lines: list[str]) -> str:
        low = " ".join(lines).lower()
        low_ns = low.replace(" ", "")
        if "spacerace" in low_ns:
            return "space"
        elif "coup" in low:
            return "coup"
        elif "realign" in low:
            return "realign"
        elif "placeinfluence" in low_ns:
            return "influence"
        elif "event:" in low_ns:
            return "event"
        elif "ussr+" in low_ns:
            return "influence"
        return "event"

    assert classify(["Turn 1,USSRAR2", "Decolonization", "Event:Decolonization", "USSR+1inThailand[0][1]"]) == "event"
    assert classify(["Turn1.USSRAR6", "Indo-PakistaniWar", "Event:Indo-PakistaniWar", "USSR+1inPakistan[0][1]"]) == "event"
    assert classify(["Turn2,USSRAR2", "NORAD", "Event:NORAD*", "Place Influence(3Ops):", "USSR+2inSaudiArabia"]) == "influence"
    assert classify(["Turn1,USSRAR4", "Vietnam Revolts", "Place Influence(2Ops):", "USSR+1inThailand[0][2]"]) == "influence"


def test_olympic_card_prose_vs_choice_buttons_and_turn_cleanup_hud_guard(monkeypatch):
    from alpha_struggle.steam_bridge.playdek_ui import has_olympic_choice_buttons, match_event_choice_button
    import scripts.play_vs_steam_ai as pvs

    # 1. Zoomed Olympic Games card preview text ("must participate or boycott.") MUST NOT trigger choice modal or match buttons!
    card_prose = [
        ("OLYMPIC GAMES", 0.99, [0.50, 0.35]),
        ("This player sponsors the Olympics. Opponent", 0.96, [0.50, 0.45]),
        ("must participate or boycott.", 0.95, [0.4995, 0.4906]),
    ]
    assert has_olympic_choice_buttons(card_prose) is False
    assert match_event_choice_button(card_prose, "olympic_boycott") is None
    assert match_event_choice_button(card_prose, "olympic_participate") is None

    # 2. Genuine Playdek Olympic Games choice dialog with separate Participate / Boycott buttons MUST trigger and match!
    dialog_items = [
        ("Participate in Olympic Games?", 0.98, [0.50, 0.32]),
        ("Participate", 0.99, [0.355, 0.580]),
        ("Boycott", 0.99, [0.645, 0.580]),
    ]
    assert has_olympic_choice_buttons(dialog_items) is True
    assert match_event_choice_button(dialog_items, "olympic_participate") == ("Participate", [0.355, 0.580])
    assert match_event_choice_button(dialog_items, "olympic_boycott") == ("Boycott", [0.645, 0.580])

    # 3. _sync_live_hud_scalars MUST skip while shadow awaits TURN_CLEANUP die (prevents DEFCON 2->3->4->3 double bump)
    called = []
    monkeypatch.setattr(pvs, "_req", lambda url, body=None, method="POST": called.append((url, body)) or {"changed": {}})
    pvs._sync_live_hud_scalars(
        "http://127.0.0.1:8771",
        {"vp": 11, "defcon": 3},
        {"decision_player": "US", "vp": 11, "defcon": 2, "waiting_for_die": {"roll_type": "TURN_CLEANUP", "actor": "NONE"}},
    )
    assert called == []


def test_cuban_missile_crisis_active_icon_never_traps_agent(monkeypatch):
    from alpha_struggle.engine_loader import load_ts_engine
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge
    import scripts.play_vs_steam_ai as pvs

    # 1. ShadowEngineBridge.sync_active_effects sets & clears CMC_ACTIVE_US / CMC_ACTIVE_USSR cleanly
    ts = load_ts_engine()
    bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
    bridge.state = ts.GameState()
    ts.Engine.init_game(bridge.state, 42)
    bridge.autosave_path = None
    res_on = bridge.sync_active_effects([40], cmc_us=True)
    assert "CMC_ACTIVE_US" in res_on["active_effects"]
    res_off = bridge.sync_active_effects([], clear_missing=True)
    assert "CMC_ACTIVE_US" not in res_off["active_effects"]
    assert "CMC_ACTIVE_US" in res_off["cleared"]

    # 2. Layer 1: When CMC_ACTIVE_US is already known in shadow, _sync_active_effect_icons caches #40 with ZERO clicks!
    fake_frame = np.zeros((640, 1024, 3), dtype=np.uint8)
    cmc_slot = {"side": "left", "row": 1, "slot": 0, "click_xy": [0.0165, 0.181], "sig": "left:r1:deadbeef00000040"}
    clicks: list[tuple[float, float, str]] = []
    synced_payloads: list[dict] = []

    def fake_req(url, body=None, method="POST"):
        if url.endswith("/api/click_norm"):
            clicks.append((body["nx"], body["ny"], body["label"]))
            return {"ok": True}
        if url.endswith("/sync_active_effects"):
            synced_payloads.append(dict(body))
            return {"added": ["CMC_ACTIVE_US"], "cleared": []}
        return {}

    monkeypatch.setattr(pvs, "_req", fake_req)
    monkeypatch.setattr(pvs, "has_center_card_preview", lambda f: False)
    monkeypatch.setattr(pvs, "has_modal_confirm_circle", lambda f: False)
    monkeypatch.setattr(pvs, "_has_colored_continue_btn", lambda f: False)
    monkeypatch.setattr(pvs, "detect_active_effect_icon_slots", lambda f: [cmc_slot])
    monkeypatch.setattr(pvs, "ocr_roi", lambda p, f, roi: [("Play Your Action Round", 0.99, [0.50, 0.09])])

    cache: dict[str, int] = {}
    sigs = pvs._sync_active_effect_icons(
        "http://127.0.0.1:8770",
        "http://127.0.0.1:8771",
        None,
        fake_frame,
        cache,
        [],
        shadow={"active_effects": ["CMC_ACTIVE_US"], "history": []},
    )
    assert clicks == []
    assert cache[cmc_slot["sig"]] == 40
    assert sigs == [cmc_slot["sig"]]
    assert synced_payloads[-1]["cmc_us"] is True

    # 3. Layer 2: Even when CMC was NOT yet in shadow, clicking the CMC icon detects the interactive prompt,
    #    clicks Cancel (NOT the CMC icon a second time!), caches #40, and syncs cmc_us=True!
    clicks.clear()
    synced_payloads.clear()
    cache2: dict[str, int] = {}
    phase = {"step": 0}

    def fake_capture(_hud_url):
        phase["step"] += 1
        return fake_frame

    def fake_ocr(_p, _f, roi):
        if phase["step"] == 0:
            return [("Play Your Action Round", 0.99, [0.50, 0.09])]
        if phase["step"] == 1:
            if roi[0] >= 0.70:
                return [("Cancel", 0.99, [0.935, 0.727])]
            return [("Remove 2 Influence from West Germany or Turkey", 0.98, [0.50, 0.09])]
        return [("Play Your Action Round", 0.99, [0.50, 0.09])]

    monkeypatch.setattr(pvs, "_capture_raw", fake_capture)
    monkeypatch.setattr(pvs, "ocr_roi", fake_ocr)
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    pvs._sync_active_effect_icons(
        "http://127.0.0.1:8770",
        "http://127.0.0.1:8771",
        None,
        fake_frame,
        cache2,
        [],
        shadow={"active_effects": [], "history": []},
    )
    # First click inspected the icon; second click MUST be Cancel (0.935, 0.727), NEVER re-clicking (0.0165, 0.181)!
    assert len(clicks) == 2
    assert clicks[0][0] == 0.0165 and clicks[0][1] == 0.181
    assert clicks[1][0] == 0.935 and clicks[1][1] == 0.727
    assert cache2[cmc_slot["sig"]] == 40
    assert synced_payloads[-1]["active_card_ids"] == [40]
    assert synced_payloads[-1]["cmc_us"] is True


def test_scoring_card_disambiguation_3line_merge_and_drifted_camera_pan(monkeypatch):
    from alpha_struggle.steam_bridge.perception import OCRBox, ScreenPerceptor, match_card_title
    import scripts.play_vs_steam_ai as pvs

    # 1. Truncated "AMERICA SCORING" must NEVER mis-match #79 Africa Scoring!
    assert match_card_title("AMERICA SCORING", min_score=0.55) is None
    assert match_card_title("SOUTH AMERICA SCORING")[0] == 81
    assert match_card_title("S. AMERICA SCORING")[0] == 81
    assert match_card_title("CENTRAL AMERICA SCORING")[0] == 37
    assert match_card_title("AFRICA SCORING")[0] == 79
    assert match_card_title("SOUTHEAST ASIA SCORING")[0] == 38
    assert match_card_title("ASIA SCORING")[0] == 1

    # 2. 3-line stacked title ("SOUTH" / "AMERICA" / "SCORING") merges cleanly into #81 South America Scoring (never #79!)
    p = ScreenPerceptor()
    fake_boxes = [
        OCRBox(text="SOUTH", score=0.98, bbox_norm=[0.40, 0.820, 0.46, 0.838], center_norm=[0.43, 0.829]),
        OCRBox(text="AMERICA", score=0.99, bbox_norm=[0.40, 0.840, 0.46, 0.858], center_norm=[0.43, 0.849]),
        OCRBox(text="SCORING", score=0.99, bbox_norm=[0.40, 0.860, 0.46, 0.878], center_norm=[0.43, 0.869]),
    ]
    monkeypatch.setattr(p, "ocr_roi", lambda _f, _r: fake_boxes)
    detected = p.detect_hand_cards(np.zeros((640, 1024, 3), dtype=np.uint8), [0.06, 0.77, 0.94, 0.95])
    cids = [c.card_id for c in detected]
    assert 81 in cids
    assert 79 not in cids

    # 3. _pan_map_for_country: when East Germany (ny=0.1312) is clipped under top HUD due to cam_dy=-0.08,
    #    dragging back to new_dy=0.00 brings 0.1312 cleanly into [0.112, 0.758] -> MUST return 0.00, NOT fallback_dy=+0.1031!
    drags: list[tuple[float, float]] = []

    class FakeActuator:
        def __init__(self, dry_run=False):
            pass

        def drag_norm(self, win, x0, y0, x1, y1, label="", duration=0.3):
            drags.append((y0, y1))

    import alpha_struggle.steam_bridge.window_io as wio

    monkeypatch.setattr(wio, "find_twilight_window", lambda: object())
    monkeypatch.setattr(wio, "SafeActuator", FakeActuator)
    monkeypatch.setattr(pvs, "_drag_norm", lambda _u, _x0, y0, _x1, y1, **kw: drags.append((y0, y1)) or True)
    monkeypatch.setattr(pvs, "_capture_raw", lambda _u: np.zeros((640, 1024, 3), dtype=np.uint8))
    monkeypatch.setattr(pvs, "detect_camera_dy", lambda _f: 0.0)
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    new_dy, pan_dir = pvs._pan_map_for_country("http://127.0.0.1:8770", 0.1312, -0.08)
    assert pan_dir == "down"
    assert new_dy == 0.0
    assert len(drags) == 1


def test_scrolled_gamelog_merge_and_cia_revealed_hand_extraction():
    import scripts.play_vs_steam_ai as pvs

    # Simulate a 3-page vertically scrolled CIA Created* Game Log popup (overflowing Playdek's fixed box)
    page1 = [
        "Turn 2, Headline Phase",
        "CIA Created* & Decolonization",
        "Event: CIA Created*",
        "USSR reveals hand:",
        "Fidel*",
        "De-Stalinization*",
        "South America",
    ]
    page2 = [
        "De-Stalinization*",
        "South America",
        "Scoring",
        "Blockade*",
        "Warsaw Pact Formed*",
        "Nasser*",
        "Vietnam Revolts*",
    ]
    page3 = [
        "Nasser*",
        "Vietnam Revolts*",
        "Place Influence (1 Ops):",
        "US +1 in Thailand [1][0]",
    ]
    merged = pvs._merge_scrolled_gamelog_pages([page1, page2, page3])
    assert merged == [
        "Turn 2, Headline Phase",
        "CIA Created* & Decolonization",
        "Event: CIA Created*",
        "USSR reveals hand:",
        "Fidel*",
        "De-Stalinization*",
        "South America",
        "Scoring",
        "Blockade*",
        "Warsaw Pact Formed*",
        "Nasser*",
        "Vietnam Revolts*",
        "Place Influence (1 Ops):",
        "US +1 in Thailand [1][0]",
    ]

    # All 7 revealed USSR cards (including 2-line wrapped South America Scoring #81) must be extracted cleanly!
    rev_cids = pvs._extract_revealed_ussr_cards_from_gamelog(merged, us_hand_ids=set())
    assert rev_cids == [8, 33, 81, 10, 16, 15, 9]


def test_find_open_gamelog_popups_ignores_dark_navy_hand_tray():
    from alpha_struggle.steam_bridge.playdek_ui import find_open_gamelog_popups

    # Simulate Playdek frame: dark-navy empty Player Hand tray (BGR ~(70, 38, 22)) across y=0.76..0.93
    # and light-gray/red/blue bottom Game Log tab bar at y=0.94..0.999 -> must return ZERO open popups!
    frame = np.full((640, 1024, 3), (120, 110, 100), dtype=np.uint8)
    frame[int(0.76 * 640) : int(0.935 * 640), :] = (70, 38, 22)
    frame[int(0.94 * 640) : 640, :] = (160, 158, 156)
    assert find_open_gamelog_popups(frame) == []

    # Paint lighter-gray Headline popup (gray=82) at x=0.40 AND warm dark-brown USSR popup (R-B ~ 22) at x=0.63!
    frame[int(0.74 * 640) : int(0.995 * 640), int(0.31 * 1024) : int(0.495 * 1024)] = (82, 82, 82)
    frame[int(0.74 * 640) : int(0.995 * 640), int(0.53 * 1024) : int(0.725 * 1024)] = (24, 32, 46)
    popups = find_open_gamelog_popups(frame)
    assert len(popups) == 2
    assert abs(popups[0] - 0.402) < 0.015 and abs(popups[1] - 0.627) < 0.015


def test_gamelog_popup_header_target_validation():
    from scripts import play_vs_steam_ai as pvs

    # Adjacent shifted US AR4 popup (containing 'USSR +3 in Romania' in body) MUST be rejected for T1 USSR AR5!
    us_ar4_popup = [
        "Turn1,USAR4",
        "PlaceInfluence(1Ops):",
        "US+1inWestGermany[4][0]",
        "Event:RomanianAbdication*",
        "USSR+3inRomania[0][3]",
    ]
    assert pvs._gamelog_popup_matches_target(us_ar4_popup, turn=1, ar=5) is False

    # Stale T2 USSR AR1 popup MUST be rejected when querying T2 USSR AR2!
    stale_ar1 = ["Turn2,USSRAR1", "De-Stalinization", "Coup(3Ops):"]
    assert pvs._gamelog_popup_matches_target(stale_ar1, turn=2, ar=2) is False
    assert pvs._gamelog_popup_matches_target(stale_ar1, turn=2, ar=1) is True

    # Real T2 USSR AR2 popup passes cleanly; rejected as Headline (ar=0)
    real_ar2 = ["Turn 2, USSR AR2", "Socialist Governments", "Event: Socialist Governments"]
    assert pvs._gamelog_popup_matches_target(real_ar2, turn=2, ar=2) is True
    assert pvs._gamelog_popup_matches_target(real_ar2, turn=2, ar=0) is False

    # Real Headline popup passes for ar=0 on matching turn, rejected for ar=1 or wrong turn
    hl_popup = ["Turn 2, Headline Phase", "NORAD* & Containment*", "Event: Containment*"]
    assert pvs._gamelog_popup_matches_target(hl_popup, turn=2, ar=0) is True
    assert pvs._gamelog_popup_matches_target(hl_popup, turn=2, ar=1) is False
    assert pvs._gamelog_popup_matches_target(hl_popup, turn=1, ar=0) is False

    # Non-scrolling short popup with 1-char OCR jitter ('lraq' vs 'Iraq') must NOT be appended twice!
    short_p1 = ["Turn1,USSRAR1", "NATO*", "Place Influence(4Ops):", "USSR+2inlraq[0][3]", "USSR+1inWestGermany", "[3][1]"]
    short_p2 = ["Turn1,USSRAR1", "NATO*", "PlaceInfluence(4Ops):", "USSR+2inIraq[0][3]", "USSR+1inWestGermany", "[3][1]"]
    assert pvs._merge_scrolled_gamelog_pages([short_p1, short_p2]) == short_p1

    # Pixel-exact Game Log popup x-span detector finds the charcoal popup box without clipping or navy-tray bleed
    frame = np.full((640, 1024, 3), (120, 110, 100), dtype=np.uint8)
    frame[int(0.76 * 640) : int(0.93 * 640), :] = (70, 38, 22)  # dark-navy Player Hand tray
    frame[int(0.74 * 640) : int(0.99 * 640), int(0.50 * 1024) : int(0.695 * 1024)] = (32, 32, 32)
    span = pvs._find_opened_gamelog_popup_xspan(frame, target_x=0.61)
    assert span is not None
    assert abs(span[0] - 0.50) < 0.015 and abs(span[1] - 0.695) < 0.015


def test_extract_paired_card_for_ussr_un_intervention():
    from scripts import play_vs_steam_ai as pvs

    # Exact OCR lines from steam_ai_live_auto.log when USSR played UN Intervention (#32) + NORAD* (#106)
    un_lines = [
        "Turn1,USSRAR2",
        "UN Intervention",
        "Event:UN Intervention",
        "USSRplaysNORAD*",
        "PlaceInfluence(3Ops):",
        "USSR+3inWestGermany",
        "[2][3]",
    ]
    assert pvs._extract_paired_card_from_gamelog(un_lines, excluded_ids={32}) == 106
    # Even with left-clipped prefix 'RplaysNORAD*'
    clipped = ["Turn 1.USSRAR2", "UN Intervention", "nt:UN Intervention", "RplaysNORAD*", "eInfluence(3Ops):"]
    assert pvs._extract_paired_card_from_gamelog(clipped, excluded_ids={32}) == 106


def test_capture_raw_returns_none_on_capture_failure_and_warm_brown_popup_detection(monkeypatch):
    from alpha_struggle.steam_bridge.playdek_ui import find_open_gamelog_popup_spans
    from scripts import play_vs_steam_ai as pvs

    # 1. _capture_raw MUST return None when /api/capture returns {"ok": False} (never serve stale raw_frame.jpg!)
    monkeypatch.setattr(pvs, "_req", lambda url, body=None, method="GET": {"ok": False, "error": "window closed"})
    opened_raw = []
    monkeypatch.setattr(pvs.urllib.request, "urlopen", lambda *a, **kw: opened_raw.append(a))
    assert pvs._capture_raw("http://127.0.0.1:8770") is None
    assert opened_raw == []

    # 2. find_open_gamelog_popup_spans detects both warm dark-brown USSR popups and gray Headline popups,
    #    while ignoring the dark-navy empty Player Hand tray (B - R > 12).
    frame = np.full((640, 1024, 3), (125, 118, 110), dtype=np.uint8)
    frame[int(0.76 * 640) : int(0.93 * 640), :] = (76, 48, 36)  # dark-navy empty Player Hand tray (BGR: B-R=+40)
    # Warm dark-brown USSR Game Log popup (BGR: B=40, G=52, R=64 -> gray=55, B-R=-24)
    frame[int(0.72 * 640) : int(0.99 * 640), int(0.42 * 1024) : int(0.61 * 1024)] = (40, 52, 64)
    # Lighter gray Headline Game Log popup (BGR: B=84, G=82, R=80 -> gray=82, B-R=+4)
    frame[int(0.68 * 640) : int(0.99 * 640), int(0.10 * 1024) : int(0.29 * 1024)] = (84, 82, 80)
    spans = find_open_gamelog_popup_spans(frame)
    assert len(spans) == 2
    assert abs(spans[0][0] - 0.10) < 0.015 and abs(spans[0][1] - 0.29) < 0.015
    assert abs(spans[1][0] - 0.42) < 0.015 and abs(spans[1][1] - 0.61) < 0.015


def test_focus_window_refuses_when_macos_system_dialog_is_frontmost(monkeypatch):
    import sys
    import types
    import platform
    from alpha_struggle.steam_bridge import window_io

    monkeypatch.setattr(platform, "system", lambda: "Darwin")

    class FakeApp:
        def __init__(self, pid: int, name: str):
            self._pid = pid
            self._name = name
            self.activated = False

        def activateWithOptions_(self, _opts):
            self.activated = True
            return True

    target_app = FakeApp(45491, "TwilightStruggle")
    state = {"wins": []}

    fake_quartz = types.SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda _opts, _wid: list(state["wins"]),
    )
    fake_appkit = types.SimpleNamespace(
        NSRunningApplication=types.SimpleNamespace(runningApplicationWithProcessIdentifier_=lambda pid: target_app if pid == 45491 else None),
        NSApplicationActivateIgnoringOtherApps=1,
    )
    monkeypatch.setitem(sys.modules, "Quartz", fake_quartz)
    monkeypatch.setitem(sys.modules, "AppKit", fake_appkit)

    rect = window_io.WindowRect(x=0, y=0, width=1024, height=640, pid=45491)
    # 1. UserNotificationCenter modal on screen -> MUST return False without calling activateWithOptions_!
    state["wins"] = [
        {"kCGWindowLayer": 8, "kCGWindowOwnerPID": 1217, "kCGWindowOwnerName": "UserNotificationCenter", "kCGWindowBounds": {"Width": 420, "Height": 180}},
        {"kCGWindowLayer": 0, "kCGWindowOwnerPID": 45491, "kCGWindowOwnerName": "TwilightStruggle", "kCGWindowBounds": {"Width": 1024, "Height": 668}},
    ]
    assert window_io.focus_window(rect) is False
    assert target_app.activated is False

    # 2. Normal unfocused app where activateWithOptions_ returns True but WindowServer frontmost PID never changes -> False!
    state["wins"] = [
        {"kCGWindowLayer": 0, "kCGWindowOwnerPID": 999, "kCGWindowOwnerName": "Terminal", "kCGWindowBounds": {"Width": 800, "Height": 600}},
        {"kCGWindowLayer": 0, "kCGWindowOwnerPID": 45491, "kCGWindowOwnerName": "TwilightStruggle", "kCGWindowBounds": {"Width": 1024, "Height": 668}},
    ]
    assert window_io.focus_window(rect) is False
    assert target_app.activated is True

    # 3. Already frontmost in WindowServer Z-order -> returns True (even without AppKit runloop!)
    state["wins"] = [
        {"kCGWindowLayer": 0, "kCGWindowOwnerPID": 45491, "kCGWindowOwnerName": "TwilightStruggle", "kCGWindowBounds": {"Width": 1024, "Height": 668}},
    ]
    assert window_io.focus_window(rect) is True


def test_ensure_card_in_hand_evicts_guessed_scoring_cards_blocking_china_card():
    from alpha_struggle.engine_loader import load_ts_engine
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge

    ts = load_ts_engine()
    bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
    bridge.state = ts.GameState()
    bridge.autosave_path = None
    bridge.macro_influence = False
    bridge.step_count = 0
    bridge.synced_turns = {"US": 1, "USSR": 0}
    bridge.history = []
    bridge.model_update = 0
    bridge.model_label = "test"
    bridge.backend_kind = "test"
    bridge.device = "cpu"
    bridge.use_mcts = False

    # Place shadow on T1 AR5 USSR SELECT_CARD with 2 unknown guessed scoring cards (#2, #3) in USSR's hand
    bridge.import_board_state(
        {
            "turn": 1,
            "ar": 5,
            "phase": "ACTION_ROUND",
            "decision_player": "USSR",
            "china_card_holder": "USSR",
            "china_card_playable": True,
        }
    )
    for cid in list(bridge.get_hand_ids("USSR")):
        bridge.state.set_card_location(cid, ts.CardLocation.DRAW_DECK)
    for cid in (2, 3, 12, 29, 30):
        bridge.state.set_card_location(cid, ts.CardLocation.HAND_USSR_UNKNOWN)

    # Initially, held-scoring-card rule (2 scoring cards, 2 ARs left) makes China Card #6 illegal!
    legal_before = {a.get("target_card_id") for a in bridge.legal_actions()}
    assert 6 not in legal_before

    # ensure_card_in_hand("USSR", 6) evicts 1 unknown scoring card -> hand size preserved (5) & China Card #6 becomes legal!
    res = bridge.ensure_card_in_hand("USSR", 6)
    assert res["ok"] is True
    assert len(res["evicted_scoring"]) == 1
    assert len(bridge.get_hand_ids("USSR")) == 5
    legal_after = {a.get("target_card_id") for a in bridge.legal_actions()}
    assert 6 in legal_after

    # Also verify when CIA Created marked USSR's guessed hand as HAND_USSR_KNOWN!
    for cid in list(bridge.get_hand_ids("USSR")):
        bridge.state.set_card_location(cid, ts.CardLocation.DRAW_DECK)
    for cid in (2, 3, 12, 29, 30):
        bridge.state.set_card_location(cid, ts.CardLocation.HAND_USSR_KNOWN)
    assert 6 not in {a.get("target_card_id") for a in bridge.legal_actions()}
    res_known = bridge.ensure_card_in_hand("USSR", 6)
    assert res_known["ok"] is True and len(res_known["evicted_scoring"]) == 1
    assert 6 in {a.get("target_card_id") for a in bridge.legal_actions()}
    assert len(bridge.get_hand_ids("USSR")) == 5


def test_import_board_state_refills_ussr_hand_after_preserving_early_war_discard():
    from alpha_struggle.engine_loader import load_ts_engine
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge

    ts = load_ts_engine()
    bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
    bridge.state = ts.GameState()
    ts.Engine.init_game(bridge.state, 42)
    bridge.autosave_path = None
    bridge.macro_influence = False
    bridge.step_count = 0
    bridge.synced_turns = {"US": 3, "USSR": 0}
    bridge.history = []
    bridge.model_update = 0
    bridge.model_label = "test"
    bridge.backend_kind = "test"
    bridge.device = "cpu"
    bridge.use_mcts = False

    # Simulate end of Early War (T3): most Early War cards (1..35) are in DISCARD_PILE / REMOVED_FROM_GAME
    bridge.state.turn = 3
    for cid in range(1, 36):
        if cid != 6:
            bridge.state.set_card_location(cid, ts.CardLocation.DISCARD_PILE if cid % 2 == 0 else ts.CardLocation.REMOVED_FROM_GAME)

    # Import Turn 4 Headline with preserve_existing=True and NO ussr_hand_count -> USSR MUST still get 9 cards (never 0-2!)
    us_t4 = [42, 61, 76, 39, 72, 60, 5, 46, 69]
    bridge.import_board_state(
        {
            "turn": 4,
            "ar": 0,
            "phase": "HEADLINE",
            "decision_player": "US",
            "us_hand": us_t4,
            "preserve_existing": True,
        }
    )
    assert len(bridge.get_hand_ids("US")) == 9
    assert len(bridge.get_hand_ids("USSR")) == 9
    assert set(bridge.get_hand_ids("US")).isdisjoint(set(bridge.get_hand_ids("USSR")))


def test_cia_created_right_menu_fallback_uses_post_legal_actions_not_get():
    from pathlib import Path
    from scripts import play_vs_steam_ai as pvs

    # Static regression guard: /legal_actions is a POST-only endpoint on shadow_engine_server;
    # calling it with method="GET" silently 404s and commits the wrong shadow action ID (e.g. COUP on PlaceInfluence)!
    src = (Path(__file__).resolve().parent.parent / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    assert '/legal_actions", method="GET"' not in src
    assert "/legal_actions', method='GET'" not in src
    assert pvs._match_right_button([("PlaceInfluence", 0.99, [0.865, 0.421])], "op_mode_influence") is not None
    assert pvs._match_right_button([("PlaceInfluence", 0.99, [0.865, 0.421])], "op_mode_coup") is None


def test_launcher_recovers_only_on_client_crash_exit3_and_stops_on_pause_exit2(monkeypatch):
    from scripts import launch_steam_ai as lsa

    monkeypatch.setattr(lsa, "_ensure_daemons", lambda **kw: ([], "http://127.0.0.1:8771", "http://127.0.0.1:8770"))
    monkeypatch.setattr(lsa.time, "sleep", lambda _s: None)

    # 1. exit_code=3 (Playdek client crash) triggers auto-recovery with mode='startup' and completes 2 games
    modes: list[str] = []
    rcs = iter([3, 0, 0])
    monkeypatch.setattr(lsa, "_sync_before_play", lambda mode, *a, **kw: modes.append(mode))
    monkeypatch.setattr(lsa, "_run_driver", lambda *a, **kw: next(rcs))
    assert lsa.main(["--mode", "auto", "--games", "2", "--no-log"]) == 0
    assert modes == ["auto", "startup", "new"]

    # 2. exit_code=2 (logic pause / focus loss) MUST stop immediately without restarting or forfeiting!
    modes2: list[str] = []
    monkeypatch.setattr(lsa, "_sync_before_play", lambda mode, *a, **kw: modes2.append(mode))
    monkeypatch.setattr(lsa, "_run_driver", lambda *a, **kw: 2)
    assert lsa.main(["--mode", "auto", "--games", "3", "--no-log"]) == 2
    assert modes2 == ["auto"]


def test_defcon2_self_heal_coup_never_clicks_battleground_cuba(monkeypatch):
    from alpha_struggle.steam_bridge.shadow_sync import COUNTRIES_BY_ID
    from scripts import play_vs_steam_ai as pvs

    dummy_frame = np.zeros((640, 1024, 3), dtype=np.uint8)
    countries = {str(cid): [0.2 + 0.005 * (cid % 50), 0.3] for cid in COUNTRIES_BY_ID}
    clicked_labels: list[str] = []

    monkeypatch.setattr(pvs, "detect_camera_dy", lambda _f: 0.0)
    # Even if Cuba (#71) and Angola (#59) are glowing, at DEFCON 2 self-heal MUST NEVER click any battleground!
    monkeypatch.setattr(pvs, "find_glowing_countries", lambda _f, _c: [71, 59, 69])
    monkeypatch.setattr(pvs, "_req", lambda url, body=None, method="POST": clicked_labels.append((body or {}).get("label", "")) or {"ok": True})
    monkeypatch.setattr(pvs, "_capture_raw", lambda _u: dummy_frame)
    monkeypatch.setattr(pvs, "ocr_roi", lambda *a, **kw: [("Select Coup Country", 0.99, [0.5, 0.1])])
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    pvs._resolve_unexpected_coup_or_realign(
        "http://127.0.0.1:8770",
        perceptor=None,
        countries=countries,
        initial_frame=dummy_frame,
        top_flat="ar5usselectcoupcountry",
        cur_defcon=2,
    )
    assert clicked_labels, "Expected safe non-battleground clicks"
    assert clicked_labels[0] == "Heal Coup/Realign/War Nicaragua"
    for lbl in clicked_labels:
        for cid, meta in COUNTRIES_BY_ID.items():
            if meta.get("battleground"):
                assert meta["name"] not in lbl, f"DEFCON 2 self-heal clicked battleground {meta['name']}!"


def test_sync_peeked_cards_for_our_man_in_tehran():
    from alpha_struggle.engine_loader import load_ts_engine
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge

    ts = load_ts_engine()
    bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
    bridge.state = ts.GameState()
    ts.Engine.init_game(bridge.state, 42)
    bridge.autosave_path = None
    bridge.macro_influence = False
    bridge.step_count = 0
    bridge.synced_turns = {"US": 5, "USSR": 0}
    bridge.history = []
    bridge.model_update = 0
    bridge.model_label = "test"
    bridge.backend_kind = "test"
    bridge.device = "cpu"
    bridge.use_mcts = False

    # Simulate Tehran (#108) revealing [2, 14, 31, 45, 104] in PEEKED_TEMP, while Steam actually revealed [74, 68, 5, 54, 76]
    bridge.import_board_state({"turn": 5, "ar": 5, "phase": "ACTION_ROUND", "decision_player": "US", "us_hand": [19, 63, 40, 51]})
    ctx = bridge.state.ctx()
    ctx.resolving_card = 108
    ctx.remaining_steps = 5
    ctx.allow_early_stop = 1
    for cid in (2, 14, 31, 45, 104):
        bridge.state.set_card_location(cid, ts.CardLocation.PEEKED_TEMP)
    ussr_before = len(bridge.get_hand_ids("USSR"))

    res = bridge.sync_peeked_cards([74, 68, 5, 54, 76])
    assert res["ok"] is True
    assert set(res["peeked_ids"]) == {74, 68, 5, 54, 76}
    assert len(bridge.get_hand_ids("USSR")) == ussr_before
    legal_cids = {a.get("target_card_id") for a in bridge.legal_actions() if a.get("target_card_id") is not None}
    assert legal_cids == {74, 68, 5, 54, 76}


def test_has_zoomed_scoring_card_overlay_distinguishes_overlay_from_bare_scoring_panel():
    from alpha_struggle.steam_bridge.playdek_ui import has_zoomed_scoring_card_overlay

    # 1. Bare dark Scoring Summary panel (y=0.15..0.69) -> False
    bare = np.full((640, 1024, 3), (65, 62, 58), dtype=np.uint8)
    bare[int(0.15 * 640) : int(0.69 * 640), int(0.16 * 1024) : int(0.84 * 1024)] = (88, 84, 80)
    assert has_zoomed_scoring_card_overlay(bare) is False

    # 2. Zoomed white-bordered Scoring card preview sitting ON TOP of the panel (y=0.10..0.77, x=0.35..0.65) -> True
    overlay = bare.copy()
    overlay[int(0.10 * 640) : int(0.775 * 640), int(0.35 * 1024) : int(0.65 * 1024)] = (242, 236, 228)
    assert has_zoomed_scoring_card_overlay(overlay) is True


def test_extract_ussr_headline_card_merges_wrapped_lines_and_ignores_cia_reveals():
    from scripts import play_vs_steam_ai as pvs

    # Exact OCR lines from exp_batch_07.log L26 where 'Captured Nazi Scientist*' wrapped across 2 lines
    # and CIA Created revealed 'De-Stalinization*' right below it!
    cia_hl_lines = [
        "RHeadlinesCaptured Nazi",
        "itist*",
        "eadlinesClACreated*",
        ":CIACreated*",
        "revealsDe-Stalinization*",
        "revealsOlympicGames",
        "revealsRedScare/Purge",
    ]
    assert pvs._extract_ussr_headline_card(cia_hl_lines, excluded_ids={26}) == 18

    # Wrapped De Gaulle Leads France* (from exp_batch_04.log L189)
    degaulle_hl = [
        "FCONimprovesto3",
        "SRHeadlinesDeGaulle",
        "dsFrance*",
        "HeadlinesCapturedNazi",
        "entist*",
    ]
    assert pvs._extract_ussr_headline_card(degaulle_hl, excluded_ids={18}) == 17

    # Wrapped Independent Reds* (from exp_batch_07.log L197)
    ind_reds_hl = [
        "DEFCONimprovesto4",
        "USSRHeadlinesIndependent",
        "Reds*",
        "USHeadlinesDefectors",
        "Event:Defectors",
    ]
    assert pvs._extract_ussr_headline_card(ind_reds_hl, excluded_ids={103}) == 22


def test_detect_camera_dy_preserves_small_7px_residual_offset():
    from alpha_struggle.steam_bridge.playdek_ui import detect_camera_dy

    # 16:10 (1024x640): default reference Europe banner is y=0.220 (141px).
    # A 7px residual vertical offset after map pan (y=134px, dy=-0.0109) MUST be reported, NOT rounded to 0.0!
    frame = np.full((640, 1024, 3), (120, 115, 110), dtype=np.uint8)
    # Place saturated blue Europe banner centered at y=134px (dy=-0.0109) across x=[0.295..0.352]
    frame[129:139, 300:360] = (210, 80, 20)
    dy = detect_camera_dy(frame)
    assert dy != 0.0 and abs(dy - (-0.0109)) < 0.004


def test_sync_live_hud_scalars_skips_during_pending_coup_die_and_destal_2_moves(monkeypatch):
    from alpha_struggle.engine_loader import load_ts_engine
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge
    from scripts import play_vs_steam_ai as pvs

    # 1. _sync_live_hud_scalars MUST skip DEFCON sync while waiting_for_die is COUP (prevents 3->2->1 phantom suicide!)
    calls = []
    monkeypatch.setattr(pvs, "_req", lambda url, body=None, method="POST": calls.append((url, body)) or {"changed": {}})
    pvs._sync_live_hud_scalars(
        "http://127.0.0.1:8771",
        {"vp": 8, "defcon": 2},
        {"decision_player": "US", "vp": 8, "defcon": 3, "waiting_for_die": {"roll_type": "COUP", "actor": "US"}},
    )
    assert calls == []

    # 2. De-Stalinization* (#33) with 2 removals (Israel, Syria) + 2 placements (Angola, Laos/Cambodia)
    #    replays cleanly via CONFIRM_DONE after Stage 0 removals with ZERO phantom Argentina (#82)!
    ts = load_ts_engine()
    bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
    bridge.state = ts.GameState()
    bridge.autosave_path = None
    bridge.macro_influence = False
    bridge.step_count = 0
    bridge.synced_turns = {"US": 2, "USSR": 0}
    bridge.history = []
    bridge.model_update = 0
    bridge.model_label = "test"
    bridge.backend_kind = "test"
    bridge.device = "cpu"
    bridge.use_mcts = False
    bridge.import_board_state(
        {
            "turn": 2,
            "ar": 5,
            "phase": "ACTION_ROUND",
            "decision_player": "USSR",
        }
    )
    bridge.state.set_country(23, 0, 1)  # Israel
    bridge.state.set_country(22, 0, 1)  # Syria
    bridge.state.set_country(5, 0, 4)   # Finland

    def fake_req(url: str, body=None, method="POST"):
        path = url.rsplit("/", 1)[-1]
        if path == "summary":
            return bridge.summary()
        if path == "legal_actions":
            return {"actions": bridge.legal_actions()}
        if path == "ensure_card_in_hand":
            return bridge.ensure_card_in_hand(body["side"], body["card_id"])
        if path == "commit_action":
            return {"record": bridge.commit_action(body["flat_action_id"])}
        raise AssertionError(f"Unexpected RPC {url}")

    monkeypatch.setattr(pvs, "_req", fake_req)
    destal_lines = [
        "Turn2.USSRAR5",
        "De-Stalinization",
        "Event:De-Stalinization*",
        "USSR-1inIsrael[0][0]",
        "USSR-1inSyria[O][0]",
        "USSR+1inAngola[O][1]",
        "USSR+1inLaos/Cambodia",
        "[0][1]",
    ]
    ok = pvs._sync_ussr_from_gamelog_lines("http://127.0.0.1:8771", destal_lines, bridge.summary())
    assert ok is True
    c_map = bridge.summary()["countries"]
    assert c_map.get("5") == [0, 4]        # Finland untouched!
    assert c_map.get("59") == [0, 1]       # Angola +1!
    assert c_map.get("35") == [0, 1]       # Laos/Cambodia +1!
    assert "82" not in c_map               # ZERO phantom Argentina!


def test_gamelog_read_always_closes_popup_and_avoids_floating_card_dock(monkeypatch):
    from alpha_struggle.steam_bridge.playdek_ui import find_open_gamelog_popup_spans
    from scripts import play_vs_steam_ai as pvs

    # 1. Dimmed navy hand tray under zoomed-card modal (BGR: B=34, G=23, R=21 -> B-R=+13) MUST NOT trigger!
    dimmed = np.full((640, 1024, 3), (45, 42, 40), dtype=np.uint8)
    dimmed[int(0.76 * 640) : int(0.995 * 640), int(0.76 * 1024) : int(0.96 * 1024)] = (34, 23, 21)
    assert find_open_gamelog_popup_spans(dimmed) == []

    # 2. _safe_gamelog_header_click_x avoids the floating card dock (0.70..0.785) for popups under it!
    hx_left = pvs._safe_gamelog_header_click_x(0.600, 0.795, 0.698)
    assert 0.61 <= hx_left < 0.690
    hx_right = pvs._safe_gamelog_header_click_x(0.696, 0.894, 0.785)
    assert 0.80 <= hx_right <= 0.88

    # 3. _read_latest_ussr_gamelog MUST close a late-animating popup even when the first f_open capture
    #    returns no popup (simulating T2 Headline Nasser* & CIA Created* where popup opened >0.55s late)!
    closed_frame = np.full((640, 1024, 3), (120, 110, 100), dtype=np.uint8)
    closed_frame[int(0.76 * 640) : int(0.935 * 640), :] = (70, 38, 22)
    closed_frame[int(0.94 * 640) : 640, :] = (160, 158, 156)

    open_frame = closed_frame.copy()
    open_frame[int(0.74 * 640) : int(0.995 * 640), int(0.600 * 1024) : int(0.795 * 1024)] = (34, 34, 34)

    clicks: list[dict] = []
    # Capture sequence after Open USSR Game Log:
    # 1st capture (f_open): still closed (animating!)
    # 2nd capture (f_retry): STILL closed (extra slow) -> triggers subtitle fallback
    # 3rd capture (finally -> recheck_if_empty): NOW OPEN! -> MUST click safe header x (<0.690, y=0.712)!
    # 4th capture (verify closed): closed!
    captures = iter([closed_frame, closed_frame, open_frame, closed_frame])
    monkeypatch.setattr(pvs, "_capture_raw", lambda _u: next(captures))
    monkeypatch.setattr(pvs, "_req", lambda url, body=None, method="POST": clicks.append(dict(body or {})) or {"ok": True})
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        pvs,
        "ocr_roi",
        lambda _p, _f, _roi: [
            ("Turn 2, Headline Phase", 0.99, [0.698, 0.955]),
            ("Nasser* & CIA Created*", 0.99, [0.698, 0.982]),
        ],
    )

    lines = pvs._read_latest_ussr_gamelog("http://127.0.0.1:8770", None, closed_frame, turn=2, ar=0, retries=1)
    assert lines == ["Turn 2, Headline Phase", "Nasser* & CIA Created*"]
    assert len(clicks) == 2
    assert clicks[0]["label"] == "Open USSR Game Log"
    assert clicks[1]["label"] == "Close Game Log Header"
    assert clicks[1]["ny"] == 0.712
    assert 0.61 <= clicks[1]["nx"] < 0.690  # Safely clear of the floating card dock (0.70..0.785)!


def test_right_menu_ocr_ready_ignores_bare_asia_map_and_detects_real_buttons():
    from scripts import play_vs_steam_ai as pvs

    # Exact OCR from bare map on T3 AR6 after De Gaulle ResolveEventFirst (China's red flag sits
    # inside _has_right_action_menu's ROI, so only OCR button labels may mark the menu as open!)
    bare_map_items = [
        ("Asia", 0.87, [0.725, 0.353]),
        ("ToU.S.A", 0.92, [0.957, 0.373]),
        ("East", 0.99, [0.658, 0.458]),
        ("South East Asia", 0.91, [0.747, 0.526]),
        ("DE GAULLE", 0.94, [0.742, 0.706]),
    ]
    assert pvs._right_menu_ocr_ready(bare_map_items) is False

    # Real open right-side PlayMode / OpMode buttons -> True
    assert pvs._right_menu_ocr_ready([("Place Influence", 0.98, [0.865, 0.356]), ("Coup Attempt", 0.97, [0.865, 0.490])]) is True
    assert pvs._right_menu_ocr_ready([("ResolveEventFirst", 0.96, [0.866, 0.291])]) is True


def test_gamelog_popup_spans_survive_stacked_bottom_text_and_keep_adjacent_popups_split():
    from alpha_struggle.steam_bridge.playdek_ui import find_open_gamelog_popup_spans

    # 1. Single open USSR popup at [0.528..0.725] whose 2-line bright beige bottom text dips m_bot to ~0.52
    # on a few 1px vertical stroke columns (exact regression from T1 AR3 US/Japan Mutual Defense Pact*).
    base = np.full((640, 1024, 3), (120, 110, 100), dtype=np.uint8)
    base[int(0.76 * 640) : int(0.935 * 640), :] = (70, 38, 22)
    base[int(0.94 * 640) : 640, :] = (160, 158, 156)

    single = base.copy()
    single[int(0.74 * 640) : int(0.995 * 640), 541:742] = (32, 34, 48)
    # Paint 1px vertical bright beige text strokes across ~45% of the bottom band (m_bot = 0.55 < 0.65)
    y_bot0, y_bot1 = int(0.945 * 640), int(0.990 * 640)
    stroke_end = y_bot0 + int(0.45 * (y_bot1 - y_bot0))
    for col in (647, 651, 662):
        single[y_bot0:stroke_end, col] = (205, 220, 232)
    spans = find_open_gamelog_popup_spans(single)
    assert len(spans) == 1
    assert 0.52 <= spans[0][0] <= 0.54 and 0.71 <= spans[0][1] <= 0.73

    # 2. Two adjacent side-by-side popups separated by a 2px bright border in y=0.76..0.92 MUST stay split!
    dual = base.copy()
    dual[int(0.74 * 640) : int(0.995 * 640), 313:713] = (32, 34, 48)
    dual[int(0.76 * 640) : int(0.92 * 640), 511:513] = (175, 175, 175)
    dual_spans = find_open_gamelog_popup_spans(dual)
    assert len(dual_spans) == 2
    assert dual_spans[0][2] < 0.45 and dual_spans[1][2] > 0.55


def test_scoring_card_ids_include_sea_scoring_38_and_not_iran_iraq_war_102():
    from alpha_struggle.steam_bridge.shadow_sync import CARDS_BY_ID
    from scripts.auto_play_steam import SCORING_CARD_IDS

    assert 38 in SCORING_CARD_IDS  # Southeast Asia Scoring
    assert 102 not in SCORING_CARD_IDS  # Iran-Iraq War (NOT a scoring card!)
    assert SCORING_CARD_IDS == {1, 2, 3, 37, 38, 79, 81}
    for cid in SCORING_CARD_IDS:
        assert "scoring" in CARDS_BY_ID[cid]["name"].lower()
        assert int(CARDS_BY_ID[cid]["ops"]) == 0


def test_unexpected_discard_respects_blockade_3ops_threshold_and_declines_low_ops(monkeypatch):
    from scripts import play_vs_steam_ai as pvs

    class _CardObj:
        def __init__(self, cid: int, name: str, x: float):
            self._d = {"card_id": cid, "name": name, "click_norm": [x, 0.888], "match_score": 0.99}

        def to_dict(self):
            return dict(self._d)

    class _FakePerceptor:
        def detect_hand_cards(self, _f, _roi):
            # Only 1-Op cards in hand (exact T3 AR6 Blockade scenario: Nasser + Truman Doctrine!)
            return [_CardObj(15, "Nasser", 0.45), _CardObj(19, "Truman Doctrine", 0.58)]

    dummy_frame = np.zeros((640, 1024, 3), dtype=np.uint8)
    clicks: list[dict] = []
    monkeypatch.setattr(pvs, "_req", lambda url, body=None, method="POST": clicks.append(dict(body or {})) or {"ok": True})
    monkeypatch.setattr(pvs, "ocr_roi", lambda _p, _f, _roi: [("Decline", 0.99, [0.89, 0.72])])
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    assert pvs._effective_us_card_ops(15, ()) == 1
    assert pvs._effective_us_card_ops(13, ("CONTAINMENT_ACTIVE",)) == 3  # 2-Op + Containment = 3 Ops!
    assert pvs._effective_us_card_ops(34, ("PURGE_US_ACTIVE",)) == 3  # 4-Op - Red Scare = 3 Ops!

    ok = pvs._resolve_unexpected_discard_prompt(
        "http://127.0.0.1:8770",
        _FakePerceptor(),
        dummy_frame,
        top_txt="ar6:us discard a card of 3 ops or greater (blockade)",
        active_effects=(),
    )
    assert ok is True
    assert len(clicks) == 1
    assert "Decline Discard" in clicks[0]["label"]
    assert all("Nasser" not in c["label"] and "Truman" not in c["label"] for c in clicks)


def test_unexpected_coup_realign_checks_attemptrealign_and_advances_past_rejected_target(monkeypatch):
    from scripts import play_vs_steam_ai as pvs

    assert pvs._is_coup_realign_war_prompt("ar2usattemptrealignment") is True
    assert pvs._is_coup_realign_war_prompt("ar2usselectcoupcountry") is True
    assert pvs._is_coup_realign_war_prompt("ar2usplayyouractionround") is False

    dummy_frame = np.zeros((640, 1024, 3), dtype=np.uint8)
    countries = {"23": [0.531, 0.370], "24": [0.578, 0.365]}
    clicked: list[str] = []
    # First click (#23 Israel) is rejected (banner STILL shows Attempt Realignment!);
    # Second click (#24 Iraq) is accepted (banner switches to Play Your Action Round)!
    ocr_seq = iter(
        [
            [("Select Country to Attempt Realignment", 0.99, [0.5, 0.1])],
            [("Play Your Action Round", 0.99, [0.5, 0.1])],
        ]
    )
    monkeypatch.setattr(pvs, "detect_camera_dy", lambda _f: 0.0)
    monkeypatch.setattr(pvs, "find_glowing_countries", lambda _f, _c: [23, 24])
    monkeypatch.setattr(pvs, "_req", lambda url, body=None, method="POST": clicked.append((body or {}).get("label", "")) or {"ok": True})
    monkeypatch.setattr(pvs, "_capture_raw", lambda _u: dummy_frame)
    monkeypatch.setattr(pvs, "ocr_roi", lambda *a, **kw: next(ocr_seq))
    monkeypatch.setattr(pvs, "_has_glowing_right_circle", lambda _f: False)
    monkeypatch.setattr(pvs, "has_modal_confirm_circle", lambda _f: False)
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    ok = pvs._resolve_unexpected_coup_or_realign(
        "http://127.0.0.1:8770",
        perceptor=None,
        countries=countries,
        initial_frame=dummy_frame,
        top_flat="ar2usattemptrealignment",
        cur_defcon=2,
    )
    assert ok is True
    assert len(clicked) == 2
    assert "Israel" in clicked[0] and "Iraq" in clicked[1]


def test_abm_treaty_ussr_defcon2_battleground_coup_syncs_event_first():
    from alpha_struggle.engine_loader import load_ts_engine
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge
    from scripts import play_vs_steam_ai as pvs

    ts = load_ts_engine()
    bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
    bridge.state = ts.GameState()
    ts.Engine.init_game(bridge.state, 42)
    bridge.autosave_path = None
    bridge.macro_influence = False
    bridge.step_count = 0
    bridge.synced_turns = {"US": 5, "USSR": 5}
    bridge.history = []
    bridge.model_update = 0
    bridge.model_label = "test"
    bridge.backend_kind = "test"
    bridge.device = "cpu"
    bridge.use_mcts = False

    bridge.import_board_state(
        {
            "turn": 5,
            "ar": 4,
            "phase": "ACTION_ROUND",
            "decision_player": "USSR",
            "vp": -5,
            "defcon": 2,
            "countries": {"70": [3, 1]},  # Panama (battleground) with US influence
            "us_hand": [37, 62, 71, 80],
        }
    )

    def _fake_req(url: str, body=None, method="POST"):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(body["side"], body["card_id"])
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(body["flat_action_id"])}
        if url.endswith("/commit_die_roll"):
            return {"record": bridge.commit_die_roll(body["roller_die"], body.get("opp_die", 1))}
        return {"ok": True}

    orig_req = pvs._req
    pvs._req = _fake_req
    try:
        ok = pvs._sync_ussr_from_gamelog_lines(
            "http://fake-engine",
            ["COUP ATTEMPT IN PANAMA", "ABM TREATY"],
            bridge.summary(),
            modal_card_id=57,
            modal_mode="coup",
            modal_country_id=70,
            modal_die=1,
        )
    finally:
        pvs._req = orig_req

    assert ok is True
    s = bridge.summary()
    # ABM Treaty Event improved DEFCON 2->3, then Coup Panama degraded 3->2 (NOT DEFCON 1 game over!)
    assert s["is_terminal"] is False
    assert s["defcon"] == 2
    assert s["decision_player"] == "US"


def test_drag_norm_posts_to_hud_api_endpoint_first(monkeypatch):
    from scripts import play_vs_steam_ai as pvs

    calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(pvs, "_req", lambda url, body=None, method="POST": calls.append((url, dict(body or {}))) or {"ok": True})
    assert pvs._drag_norm("http://127.0.0.1:8770", 0.86, 0.972, 0.14, 0.972, label="Scroll", duration=0.35) is True
    assert len(calls) == 1
    assert calls[0][0] == "http://127.0.0.1:8770/api/drag_norm"
    assert calls[0][1]["src_nx"] == 0.86 and calls[0][1]["dst_nx"] == 0.14


def test_blockade_empty_hand_import_and_pass_sync_advance_cleanly():
    from alpha_struggle.engine_loader import load_ts_engine
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge
    from scripts import play_vs_steam_ai as pvs

    ts = load_ts_engine()
    bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
    bridge.state = ts.GameState()
    ts.Engine.init_game(bridge.state, 42)
    bridge.autosave_path = None
    bridge.macro_influence = False
    bridge.step_count = 0
    bridge.synced_turns = {"US": 2, "USSR": 2}
    bridge.history = []
    bridge.model_update = 0
    bridge.model_label = "test"
    bridge.backend_kind = "test"
    bridge.device = "cpu"
    bridge.use_mcts = False

    # 1. Importing an explicit empty US hand on AR6 ACTION_ROUND (after Blockade discards US's last card)
    # MUST keep us_hand == [] with CONFIRM_DONE / PASS legal (NOT leave 8 fake random cards)!
    bridge.import_board_state(
        {
            "turn": 2,
            "ar": 6,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": -5,
            "defcon": 2,
            "china_card_holder": "US",
            "china_card_playable": False,
            "countries": {"7": [4, 1]},
            "us_hand": [],
        }
    )
    assert bridge.get_hand_ids("US") == []
    assert [a["ui_intent"] for a in bridge.legal_actions()] == ["confirm_done"]

    # 2. _commit_empty_hand_pass_in_shadow advances a stale AR6 US SELECT_CARD state cleanly into End-of-Turn!
    bridge.import_board_state(
        {
            "turn": 2,
            "ar": 6,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": -5,
            "defcon": 2,
            "china_card_holder": "US",
            "china_card_playable": False,
            "countries": {"7": [4, 1]},
            "us_hand": [34],
        }
    )

    def _fake_req(url: str, body=None, method="POST"):
        if url.endswith("/sync_observed_hand"):
            return bridge.sync_observed_hand(body["side"], body["card_ids"])
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(body["flat_action_id"])}
        return {"ok": True}

    orig_req = pvs._req
    pvs._req = _fake_req
    try:
        assert pvs._commit_empty_hand_pass_in_shadow("http://fake-engine", bridge.summary()) is True
    finally:
        pvs._req = orig_req

    s_after = bridge.summary()
    assert s_after["decision_player"] != "US"
    assert s_after["ar"] >= 7 or s_after["turn"] >= 3


def test_macos_drag_norm_holds_mousedown_and_hovers_before_mouseup(monkeypatch):
    import sys
    import types
    from alpha_struggle.steam_bridge import window_io as wio

    events: list[tuple] = []
    fake_pag = types.SimpleNamespace(
        FAILSAFE=True,
        PAUSE=0.04,
        moveTo=lambda x, y, duration=0.0: events.append(("moveTo", x, y)),
        mouseDown=lambda x, y, button="left", _pause=False: events.append(("mouseDown", x, y, button)),
        dragTo=lambda x, y, duration=0.0, button="left", mouseDownUp=True: events.append(("dragTo", x, y, mouseDownUp)),
        mouseUp=lambda x, y, button="left", _pause=False: events.append(("mouseUp", x, y, button)),
    )
    monkeypatch.setitem(sys.modules, "pyautogui", fake_pag)
    monkeypatch.setattr(wio.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(wio, "focus_window", lambda _r: True)
    monkeypatch.setattr(wio.time, "sleep", lambda s: events.append(("sleep", round(s, 3))))

    rect = wio.WindowRect(x=0, y=0, width=1024, height=640, pid=123)
    act = wio.SafeActuator(dry_run=False, click_delay=0.0)
    act.drag_norm(rect, 0.424, 0.875, 0.500, 0.468, label="Quagmire Drag", duration=0.55)
    assert [e[0] for e in events] == ["moveTo", "mouseDown", "sleep", "dragTo", "sleep", "mouseUp"]
    assert events[3][3] is False  # mouseDownUp=False so hold + hover stays intact!


def test_launch_twilight_struggle_retries_steam_uri_after_crash_cloud_sync(monkeypatch):
    from alpha_struggle.steam_bridge import window_io as wio

    now = [100.0]
    launched_cmds: list[list[str]] = []
    win_obj = wio.WindowRect(x=0, y=0, width=1024, height=640, pid=999)

    def _fake_sleep(dt: float):
        now[0] += dt

    def _fake_find():
        # Window only appears AFTER the 2nd Steam URI trigger (t >= 122s)
        return win_obj if len(launched_cmds) >= 2 else None

    monkeypatch.setattr(wio.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(wio.time, "time", lambda: now[0])
    monkeypatch.setattr(wio.time, "sleep", _fake_sleep)
    monkeypatch.setattr(wio, "find_twilight_window", _fake_find)
    monkeypatch.setattr(wio, "focus_window", lambda _w: True)
    monkeypatch.setattr(wio.subprocess, "Popen", lambda cmd, **kw: launched_cmds.append(list(cmd)))

    res = wio.launch_twilight_struggle(timeout_s=45.0, retry_interval_s=20.0, log_fn=lambda _m: None)
    assert res == win_obj
    assert len(launched_cmds) == 2
    assert launched_cmds[0] == ["open", "steam://rungameid/406290"]
    assert launched_cmds[1] == ["open", "steam://rungameid/406290"]


def test_read_space_and_milops_distinguishes_lit_gold_unlit_and_blackout():
    from scripts.import_steam_state import read_space_and_milops

    # 1. Blacked-out / dimmed overlay returns None for all tracks
    black = np.zeros((640, 1024, 3), dtype=np.uint8)
    assert read_space_and_milops(black) == {"us_space": None, "ussr_space": None, "us_mil_ops": None, "ussr_mil_ops": None}

    # 2. Lit top HUD with US Space=3, USSR Space=1, US MilOps=2, USSR MilOps=4 (plus gold next-attempt pips!)
    img = np.full((640, 1024, 3), (120, 120, 120), dtype=np.uint8)
    h, w = img.shape[:2]
    # Paint Space pips (BGR!)
    for i in range(8):
        cx = 0.293 + (i + 0.5) * 0.0170
        x0, x1 = int((cx - 0.006) * w), int((cx + 0.006) * w)
        # USSR top row: pip 0 lit red, pip 1 gold, 2..7 dark red
        img[int(0.052 * h) : int(0.059 * h), x0:x1] = (25, 32, 132) if i < 1 else ((56, 120, 144) if i == 1 else (10, 14, 65))
        # US bottom row: pips 0..2 lit blue, pips 3..4 gold, 5..7 dark blue
        img[int(0.063 * h) : int(0.070 * h), x0:x1] = (134, 106, 64) if i < 3 else ((58, 120, 144) if i < 5 else (70, 58, 38))
    # Paint MilOps pips (BGR!)
    for i in range(5):
        x0, x1 = int((0.588 + i * 0.0245) * w), int((0.588 + (i + 1) * 0.0245) * w)
        # USSR top row: 0..3 lit red, 4 dark red
        img[int(0.050 * h) : int(0.060 * h), x0:x1] = (35, 42, 110) if i < 4 else (20, 25, 60)
        # US bottom row: 0..1 lit blue, 2 gold required gap, 3..4 dark blue
        img[int(0.062 * h) : int(0.072 * h), x0:x1] = (120, 98, 62) if i < 2 else ((56, 108, 125) if i == 2 else (66, 58, 39))

    assert read_space_and_milops(img) == {"us_space": 3, "ussr_space": 1, "us_mil_ops": 2, "ussr_mil_ops": 4}


def test_import_board_state_activates_mid_late_war_deck_and_applies_discard_removed():
    from alpha_struggle.engine_loader import load_ts_engine
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge

    ts = load_ts_engine()
    bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
    bridge.state = ts.GameState()
    ts.Engine.init_game(bridge.state, 42)
    bridge.autosave_path = None
    bridge.macro_influence = False
    bridge.step_count = 0
    bridge.synced_turns = {"US": 0, "USSR": 0}
    bridge.history = []
    bridge.model_update = 0
    bridge.model_label = "test"
    bridge.backend_kind = "test"
    bridge.device = "cpu"
    bridge.use_mcts = False

    # Import Turn 8 with explicit DISCARD + REMOVED piles, Space & MilOps
    bridge.import_board_state(
        {
            "turn": 8,
            "ar": 3,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": 2,
            "defcon": 2,
            "us_space": 5,
            "ussr_space": 1,
            "us_mil_ops": 2,
            "ussr_mil_ops": 3,
            "countries": {"7": [5, 1], "8": [4, 1], "10": [3, 0], "14": [0, 3], "15": [0, 5], "25": [3, 2], "36": [4, 1], "44": [2, 3]},
            "us_hand": [37, 45, 71, 88],  # Mid & Late War cards in hand
            "discard_pile": [1, 4, 39, 57],  # Asia Scoring, Duck & Cover, Arms Race, ABM Treaty
            "removed_pile": [21, 23, 55, 82],  # NATO, Marshall Plan, Willy Brandt, Iranian Hostage Crisis
        }
    )
    st = bridge.state
    assert int(st.us_space_track) == 5 and int(st.ussr_space_track) == 1
    assert int(st.us_mil_ops) == 2 and int(st.ussr_mil_ops) == 3
    for cid in (1, 4, 39, 57):
        assert st.get_card_location(cid) == ts.CardLocation.DISCARD_PILE
    for cid in (21, 23, 55, 82):
        assert st.get_card_location(cid) == ts.CardLocation.REMOVED_FROM_GAME
    # Mid War (#60 U-2 Incident) & Late War (#92 Terrorism) MUST be active in DRAW_DECK / HAND_USSR_UNKNOWN (NOT UNAVAILABLE)!
    assert st.get_card_location(60) in (ts.CardLocation.DRAW_DECK, ts.CardLocation.HAND_USSR_UNKNOWN)
    assert st.get_card_location(92) in (ts.CardLocation.DRAW_DECK, ts.CardLocation.HAND_USSR_UNKNOWN)


def test_scan_card_pile_tab_scrolls_horizontally_and_merges_unique_cards(monkeypatch):
    from scripts import import_steam_state as iss

    class _CardObj:
        def __init__(self, cid: int, x: float):
            self._d = {"card_id": cid, "name": f"Card#{cid}", "click_norm": [x, 0.88], "match_score": 0.95}

        def to_dict(self):
            return dict(self._d)

    # Start mid-tray (cards 5..14), scroll LEFT -> finds cards 1..4 (plus rejects Mid-War ghost #66 on Turn 2!),
    # scroll LEFT again -> 0 new -> scroll RIGHT -> finds cards 15..16 -> unchanged x2 -> stops!
    pages = iter(
        [
            [_CardObj(c, 0.08 + i * 0.09) for i, c in enumerate([5, 7, 8, 9, 10, 11, 12, 13, 14])],
            [_CardObj(c, 0.08 + i * 0.09) for i, c in enumerate([1, 2, 3, 4, 5, 7, 8, 9, 10])] + [_CardObj(66, 0.72)],
            [_CardObj(c, 0.08 + i * 0.09) for i, c in enumerate([1, 2, 3, 4, 5, 7, 8, 9, 10])],
            [_CardObj(c, 0.08 + i * 0.09) for i, c in enumerate([8, 9, 10, 11, 12, 13, 14, 15, 16])],
            [_CardObj(c, 0.08 + i * 0.09) for i, c in enumerate([8, 9, 10, 11, 12, 13, 14, 15, 16])],
            [_CardObj(c, 0.08 + i * 0.09) for i, c in enumerate([8, 9, 10, 11, 12, 13, 14, 15, 16])],
        ]
    )

    class _FakePerceptor:
        def detect_hand_cards(self, _f, _roi):
            return next(pages)

    drags: list[str] = []
    monkeypatch.setattr(iss, "_req", lambda *a, **kw: {"ok": True})
    monkeypatch.setattr(iss, "_capture_raw", lambda _u: np.zeros((640, 1024, 3), dtype=np.uint8))
    monkeypatch.setattr(iss, "_api_drag", lambda *a, **kw: drags.append(kw.get("label", "")) or True)
    monkeypatch.setattr(iss.time, "sleep", lambda _s: None)

    got = iss._scan_card_pile_tab("http://127.0.0.1:8770", _FakePerceptor(), 0.276, "DISCARD", exclude_ids={14}, turn=2)
    assert got == [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 15, 16]
    assert 66 not in got  # Mid-War ghost filtered out on Turn 2!
    assert any("Left" in d for d in drags) and any("Right" in d for d in drags)


def test_restore_active_opponent_event_response_truman_doctrine():
    from alpha_struggle.engine_loader import load_ts_engine
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge
    from scripts import import_steam_state as iss

    ts = load_ts_engine()
    bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
    bridge.state = ts.GameState()
    ts.Engine.init_game(bridge.state, 42)
    bridge.autosave_path = None
    bridge.macro_influence = False
    bridge.step_count = 0
    bridge.synced_turns = {"US": 2, "USSR": 2}
    bridge.history = []
    bridge.model_update = 0
    bridge.model_label = "test"
    bridge.backend_kind = "test"
    bridge.device = "cpu"
    bridge.use_mcts = False

    bridge.import_board_state(
        {
            "turn": 2,
            "ar": 6,
            "phase": "ACTION_ROUND",
            "decision_player": "USSR",
            "vp": 10,
            "defcon": 2,
            "countries": {"13": [0, 1], "16": [0, 1], "18": [1, 1], "20": [0, 1]},  # Austria, Czech, Yugo, Bulgaria
            "us_hand": [3, 11, 17],
            "preserve_existing": False,
        }
    )

    def _fake_req(url: str, body=None, method="POST"):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(body["side"], body["card_id"])
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(body["flat_action_id"])}
        return {"ok": True}

    orig_req = iss._req
    iss._req = _fake_req
    try:
        sh = iss._restore_active_opponent_event_response(
            "http://fake-engine",
            "ar 6: ussr remove influence in 1 countries",
            (19, "Truman Doctrine"),
            [3, 11, 17],
            "USSR",
            "ACTION_ROUND",
        )
    finally:
        iss._req = orig_req

    assert sh is not None
    assert sh["decision_player"] == "US"
    assert sh["decision_type"] == "POINT_NODE"
    assert int(sh["resolving_card_id"]) == 19


def test_import_board_state_does_not_fill_ussr_hidden_hand_with_scoring_cards():
    from alpha_struggle.engine_loader import load_ts_engine
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge

    ts = load_ts_engine()
    bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
    bridge.state = ts.GameState()
    ts.Engine.init_game(bridge.state, 42)
    bridge.autosave_path = None
    bridge.macro_influence = False
    bridge.step_count = 0
    bridge.synced_turns = {"US": 1, "USSR": 1}
    bridge.history = []
    bridge.model_update = 0
    bridge.model_label = "test"
    bridge.backend_kind = "test"
    bridge.device = "cpu"
    bridge.use_mcts = False

    # Importing T1 AR6 without an explicit USSR hand must fill USSR's hidden hand from NON-scoring cards first,
    # preventing phantom "held scoring card" end-of-turn game overs!
    bridge.import_board_state(
        {
            "turn": 1,
            "ar": 6,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": 5,
            "defcon": 3,
            "countries": {"7": [5, 0], "8": [4, 0], "14": [0, 5], "15": [0, 5]},
            "us_hand": [24, 33],
            "ussr_hand_count": 2,
            "preserve_existing": False,
        }
    )
    ussr_ids = set(bridge.get_hand_ids("USSR"))
    assert ussr_ids.isdisjoint({1, 2, 3, 37, 38, 79, 81}), f"USSR hidden hand got scoring cards: {ussr_ids}"


def _make_test_bridge():
    from alpha_struggle.engine_loader import load_ts_engine
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge

    ts = load_ts_engine()
    bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
    bridge.state = ts.GameState()
    ts.Engine.init_game(bridge.state, 42)
    bridge.autosave_path = None
    bridge.macro_influence = False
    bridge.step_count = 0
    bridge.synced_turns = {"US": 1, "USSR": 1}
    bridge.history = []
    bridge.model_update = 0
    bridge.model_label = "test"
    bridge.backend_kind = "test"
    bridge.device = "cpu"
    bridge.use_mcts = False
    return bridge


def test_bear_trap_discard_never_replays_ask_not_as_event(monkeypatch):
    """Exact T6 AR1 regression: USSR discarding Ask Not (#77) for Bear Trap must NEVER run Ask Not as EVENT!"""
    from scripts import play_vs_steam_ai as pvs

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 6,
            "ar": 1,
            "phase": "ACTION_ROUND",
            "decision_player": "USSR",
            "vp": 13,
            "defcon": 3,
            "us_hand": [81, 42, 54, 53, 73, 38, 21, 72],
            "active_effects": [],
            "preserve_existing": False,
        }
    )

    def _fake_req(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(payload["side"], payload["card_id"], force_from_opp=bool(payload.get("force_from_opp", False)))
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(payload["flat_action_id"])}
        if url.endswith("/commit_die_roll"):
            return {"record": bridge.commit_die_roll(payload["roller_die"], payload.get("opp_die", 0))}
        raise AssertionError(f"Unexpected call: {url} {payload}")

    monkeypatch.setattr(pvs, "_req", _fake_req)
    trap_lines = [
        "Turn6,USSRAR1",
        '"AskNotWhat Your Country.',
        "Ⅱ*",
        'USSRdiscards"AskNotWhat',
        "YourCountry...*",
        "TrapRoll:4<=4--Trap",
        "Escaped",
        "BearTrap*isnolongerinplay.",
    ]
    # 1. When Bear Trap is NOT active in shadow, must return False without firing #77 Ask Not or draining US hand!
    ok = pvs._sync_ussr_from_gamelog_lines("http://mock", trap_lines, bridge.summary())
    assert ok is False
    assert set(bridge.get_hand_ids("US")) == {81, 42, 54, 53, 73, 38, 21, 72}
    assert bridge.summary()["resolving_card_id"] == 0

    # 2. When Bear Trap IS active in shadow, must select #77 and commit die=4 (escaped)!
    bridge.import_board_state(
        {
            "turn": 6,
            "ar": 1,
            "phase": "ACTION_ROUND",
            "decision_player": "USSR",
            "vp": 13,
            "defcon": 3,
            "us_hand": [81, 42, 54, 53, 73, 38, 21, 72],
            "preserve_existing": False,
        }
    )
    bridge.sync_active_effects([44])  # Bear Trap (#44) -> BEAR_TRAP_ACTIVE
    ok_active = pvs._sync_ussr_from_gamelog_lines("http://mock", trap_lines, bridge.summary())
    assert ok_active is True
    assert bridge.summary()["decision_player"] == "US"
    assert set(bridge.get_hand_ids("US")) == {81, 42, 54, 53, 73, 38, 21, 72}


def test_panama_canal_returned_in_drifted_us_hand_recovered_from_gamelog(monkeypatch):
    """Exact T6 AR3 regression: USSR playing Panama Canal Returned* (#64) while shadow's drifted us_hand
    spuriously holds #64 must recover cleanly via Pass 2 + force_from_opp=True instead of looping!"""
    from scripts import play_vs_steam_ai as pvs

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 6,
            "ar": 3,
            "phase": "ACTION_ROUND",
            "decision_player": "USSR",
            "vp": 13,
            "defcon": 2,
            "us_hand": [64, 21, 72, 81, 54, 53],
            "preserve_existing": False,
        }
    )
    bridge.sync_board_countries({"77": [0, 2], "14": [0, 5], "15": [0, 5], "7": [5, 0]})  # Venezuela 0/2 so USSR +1 Venezuela is legal

    def _fake_req(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(
                payload["side"], payload["card_id"], force_from_opp=bool(payload.get("force_from_opp", False))
            )
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(payload["flat_action_id"])}
        raise AssertionError(f"Unexpected call: {url} {payload}")

    monkeypatch.setattr(pvs, "_req", _fake_req)
    lines = [
        "Turn6.USSRAR3",
        "Panama Canal Returned*",
        "PlaceInfluence(1 Ops):",
        "USSR+1inVenezuela[0][3]",
        "Event:PanamaCanal",
        "Returned*",
        "US+1inPanama[1][0]",
        "US+1inCostaRica[1][0]",
        "US+1inVenezuela[1][3]",
    ]
    ok = pvs._sync_ussr_from_gamelog_lines("http://mock", lines, bridge.summary())
    assert ok is True
    assert bridge.summary()["decision_player"] == "US"
    assert 64 not in bridge.get_hand_ids("US")


def test_finish_ussr_substeps_prefers_influence_over_coup_no_phantom_norad(monkeypatch):
    """Finishing an unobserved USSR OpMode substep (e.g. after Independent Reds) must prefer INFLUENCE over COUP
    so shadow DEFCON does not drop 3->2 and trigger a phantom NORAD (#106) placement!"""
    from scripts import play_vs_steam_ai as pvs

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 2,
            "ar": 2,
            "phase": "ACTION_ROUND",
            "decision_player": "USSR",
            "vp": 5,
            "defcon": 3,
            "us_hand": [32, 33, 4, 1, 15],
            "preserve_existing": False,
        }
    )
    bridge.sync_board_countries({"0": [4, 0], "18": [0, 2], "14": [0, 3], "70": [1, 0]})  # Canada US-controlled -> NORAD armed!
    bridge.sync_active_effects([106])  # NORAD (#106) -> NORAD_ACTIVE
    bridge.ensure_card_in_hand("USSR", 22)
    # USSR plays Independent Reds (#22) EVENT_FIRST -> US resolves Yugoslavia -> USSR left with 2 Ops SELECT_OP_MODE
    sel = next(a for a in bridge.legal_actions() if a.get("target_card_id") == 22)
    bridge.commit_action(sel["flat_action_id"])
    evf = next(a for a in bridge.legal_actions() if a.get("semantic_button") in ("play_mode_event", "play_mode_event_first"))
    bridge.commit_action(evf["flat_action_id"])
    us_yugo = next(a for a in bridge.legal_actions() if a.get("target_country_id") == 18)
    bridge.commit_action(us_yugo["flat_action_id"])
    assert bridge.summary()["decision_player"] == "USSR"
    assert bridge.summary()["decision_type"] == "SELECT_OP_MODE"

    def _fake_req(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/propose_action"):
            # Even if model would prefer COUP, _finish_current_ussr_card_substeps must pick INFLUENCE!
            acts = bridge.legal_actions()
            coup_a = next((a for a in acts if a.get("semantic_button") == "op_mode_coup"), acts[0])
            return {"proposal": {**coup_a, "side": "USSR"}}
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(payload["flat_action_id"])}
        raise AssertionError(f"Unexpected call: {url} {payload}")

    monkeypatch.setattr(pvs, "_req", _fake_req)
    n = pvs._finish_current_ussr_card_substeps("http://mock")
    assert n > 0
    sh = bridge.summary()
    assert sh["decision_player"] == "US"
    assert sh["defcon"] == 3
    assert int(sh.get("resolving_card_id", 0)) != 106


def test_restore_map_pan_converges_without_limit_cycle_oscillation(monkeypatch):
    """Simulate Playdek macOS 2.4x Unity camera sensitivity from dy=-0.059: must converge cleanly
    to |dy| < 0.015 without oscillating (-0.051 <-> +0.052)."""
    from scripts import play_vs_steam_ai as pvs

    state = {"dy": -0.059, "drags": 0}

    monkeypatch.setattr(pvs, "_capture_raw", lambda _u: np.zeros((10, 10, 3), dtype=np.uint8))
    monkeypatch.setattr(pvs, "detect_camera_dy", lambda _f: round(state["dy"], 4))
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    def _fake_drag(_u, x0, y0, x1, y1, **_kw):
        state["drags"] += 1
        # Playdek Unity camera moves ~2.5x the vertical drag delta
        state["dy"] += (y1 - y0) * 2.5
        return True

    monkeypatch.setattr(pvs, "_drag_norm", _fake_drag)
    pvs._restore_map_pan("http://hud", "up")
    assert abs(state["dy"]) < 0.015, f"Failed to converge: dy={state['dy']}"
    assert state["drags"] <= 3


def test_narrow_modal_confirm_circle_ignores_undimmed_bare_map_blue_tile():
    """US-controlled blue tiles near (0.796, 0.420) on an undimmed bare map must NOT false-trigger
    has_modal_confirm_circle, whereas a genuine dimmed narrow modal MUST be detected!"""
    from alpha_struggle.steam_bridge.playdek_ui import has_modal_confirm_circle, find_modal_confirm_xy

    # 1. Undimmed 16:10 bare map (bright beige ocean ~170 gray) with bright blue US-controlled tile at (0.796, 0.420)
    bare = np.full((640, 1024, 3), (170, 175, 180), dtype=np.uint8)
    bare[245:295, 790:840] = (210, 90, 20)  # solid blue BGR (H~110, S~230, V~210)
    bare[262:278, 808:822] = (240, 240, 240)  # white digit inside tile
    assert has_modal_confirm_circle(bare) is False

    # 2. Genuine dimmed narrow modal (darkened map backdrop gray ~60) with blue+white confirm circle at (0.796, 0.420)
    modal = np.full((640, 1024, 3), (60, 60, 60), dtype=np.uint8)
    modal[245:295, 790:840] = (210, 90, 20)
    modal[260:280, 805:825] = (245, 245, 245)
    assert has_modal_confirm_circle(modal) is True
    mx, my = find_modal_confirm_xy(modal)
    assert abs(mx - 0.796) < 0.01 and abs(my - 0.420) < 0.01


def test_extract_prompt_count_ignores_ar_and_ussr_ocr_digits():
    """Exact T6 AR5 regression: 'ar 5' / '5.5.r.' must NEVER be returned as remaining influence count 5!"""
    assert extract_prompt_count("ls ar 5:us place1lnfluence 5.5.r.") == 1
    assert extract_prompt_count("ls ar 5:us place l influence 5.5.r.") == 1
    assert extract_prompt_count("ls ar 5:us place influence 5.5.r.") is None
    assert extract_prompt_count("ar 7:ussr place 3influence") == 3


def test_sync_live_hud_scalars_filters_vp_leading_one_drop(monkeypatch):
    """Exact T7 AR3 regression: 2-frame OCR misread of VP=16 as VP=6 must be ignored (requires 4 frames)."""
    from scripts import play_vs_steam_ai as pvs

    pvs._PENDING_VP_JUMP = None
    pvs._PENDING_VP_JUMP_COUNT = 0
    pvs._PENDING_DEFCON_JUMP = None

    synced = []

    def _fake_req(url: str, payload=None, timeout=10.0):
        synced.append(payload)
        return {"changed": payload}

    monkeypatch.setattr(pvs, "_req", _fake_req)
    sh = {"decision_player": "US", "waiting_for_die": None, "vp": 16, "defcon": 2}
    # 3 consecutive frames of VP=6 must NOT mutate VP=16 -> 6
    for _ in range(3):
        pvs._sync_live_hud_scalars("http://mock", {"vp": 6, "defcon": 2}, sh)
    assert synced == []
    # 4th consecutive frame confirms a genuine -10 VP swing
    pvs._sync_live_hud_scalars("http://mock", {"vp": 6, "defcon": 2}, sh)
    assert synced == [{"vp": 6}]


def test_puppet_governments_map_prompt_filters_empty_and_clicks_post_waiting_commit(monkeypatch):
    """Exact T7 AR7 regression: Puppet Governments (#66) filters to (0,0) empty countries AND catches
    Playdek's 1-frame 'waiting' flash -> 'Commit Your Decision' right after rem=1!"""
    from scripts import play_vs_steam_ai as pvs

    dummy = np.zeros((640, 1024, 3), dtype=np.uint8)
    countries = {
        "15": [0.487, 0.131],  # Poland (0/5 - occupied, must be filtered out!)
        "24": [0.577, 0.369],  # Iraq (0/0 - empty battleground!)
        "28": [0.593, 0.458],  # Saudi Arabia (0/0 - empty battleground!)
        "27": [0.604, 0.413],  # Gulf States (0/0 - empty!)
    }
    # Populate >=8 countries so board filter activates; 24, 28, 27 are empty (0,0) while 15 is (0,5)
    live_board = {15: (0, 5), 14: (0, 5), 10: (5, 8), 25: (0, 2), 36: (8, 4), 43: (9, 6), 77: (2, 4), 79: (4, 2), 24: (0, 0), 28: (0, 0), 27: (0, 0)}

    top_seq = iter([
        "ls ar 7:ussr place 3influence",
        "ls ar 7:ussr place 2influence",
        "ls ar 7:ussr place 1influence",
        "ar7:ussr waitingforopponenttodecide...",  # 1-frame flash right after 3rd click!
        "ar7:ussr commit your decision",           # Commit appears 0.45s later!
    ])
    clicks = []

    monkeypatch.setattr(pvs, "_capture_raw", lambda _u: dummy)
    monkeypatch.setattr(pvs, "read_floating_event_card", lambda _p, _f: (66, "Puppet Governments"))
    monkeypatch.setattr(pvs, "read_board_countries_from_frame", lambda _p, _f, _c: live_board)
    monkeypatch.setattr(pvs, "detect_camera_dy", lambda _f: 0.0)
    monkeypatch.setattr(pvs, "find_glowing_countries", lambda _f, _c, cam_dy=0.0: [15, 24, 28, 27])
    monkeypatch.setattr(pvs, "has_center_card_preview", lambda _f: False)
    monkeypatch.setattr(pvs, "has_modal_confirm_circle", lambda _f: False)
    monkeypatch.setattr(pvs, "_has_colored_continue_btn", lambda _f: False)
    monkeypatch.setattr(pvs, "_has_glowing_right_circle", lambda _f: False)
    monkeypatch.setattr(pvs, "find_modal_confirm_xy", lambda _f: (0.960, 0.420))
    monkeypatch.setattr(pvs, "ocr_roi", lambda _p, _f, _roi: [(next(top_seq, "commit"), 0.99, [0.5, 0.09])])
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)
    monkeypatch.setattr(pvs, "_req", lambda _u, payload=None, **_kw: clicks.append(payload) or {"ok": True})

    ok = pvs._resolve_unexpected_map_prompt("http://hud", object(), countries, "ls ar 7:ussr place 3influence", initial_frame=dummy)
    assert ok is True
    labels = [c["label"] for c in clicks]
    # Must click the 3 empty countries first (NOT Poland!), then click Commit right after the 1-frame waiting flash!
    assert not any("Poland" in lbl for lbl in labels), f"Should have filtered occupied Poland: {labels}"
    assert any("Commit Puppet Governments" in lbl for lbl in labels), f"Missed post-waiting Commit: {labels}"


def test_sync_grain_sales_card_updates_pending_op_and_preserves_hand_counts():
    """Grain Sales (#67) must sync the real Steam stolen USSR card into `pending_op_card` so AlphaStruggle
    decides itself whether to play it (Event / Ops / Space) or Return It (`CONFIRM_DONE`), preserving hand counts!"""
    from alpha_struggle.engine_loader import load_ts_engine

    ts = load_ts_engine()
    # 1. Play real stolen 4-Op card (#31 Red Scare/Purge) for 4 Ops Influence!
    b1 = _make_test_bridge()
    b1.import_board_state(
        {
            "turn": 6,
            "ar": 1,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": 10,
            "defcon": 3,
            "us_hand": [67, 21, 72, 54, 53],
            "ussr_hand_count": 5,
            "preserve_existing": False,
        }
    )
    b1.commit_action(next(a for a in b1.legal_actions() if a.get("target_card_id") == 67)["flat_action_id"])
    b1.commit_action(next(a for a in b1.legal_actions() if a.get("semantic_button") == "play_mode_event")["flat_action_id"])
    ussr_cnt_before = len(b1.get_hand_ids("USSR"))
    res = b1.sync_grain_sales_card(31)
    assert res["ok"] is True and res["card_id"] == 31
    assert b1.summary()["pending_op_card_id"] == 31
    assert len(b1.get_hand_ids("USSR")) == ussr_cnt_before
    # Model chooses OPS_INFLUENCE on #31 -> receives 4 full Ops!
    b1.commit_action(next(a for a in b1.legal_actions() if a.get("semantic_button") == "play_mode_ops_influence")["flat_action_id"])
    assert b1.summary()["decision_type"] == "POINT_NODE"
    assert b1.summary()["remaining_steps"] == 4

    # 2. Sync real stolen Scoring card (#1 Asia Scoring) -> legal actions are [EVENT, Return It],
    #    and when model chooses Return It (CONFIRM_DONE), #1 returns to HAND_USSR_KNOWN and US gets Grain Sales' 2 Ops!
    b2 = _make_test_bridge()
    b2.import_board_state(
        {
            "turn": 6,
            "ar": 1,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": 10,
            "defcon": 3,
            "us_hand": [67, 21, 72, 54, 53],
            "ussr_hand_count": 5,
            "preserve_existing": False,
        }
    )
    b2.commit_action(next(a for a in b2.legal_actions() if a.get("target_card_id") == 67)["flat_action_id"])
    b2.commit_action(next(a for a in b2.legal_actions() if a.get("semantic_button") == "play_mode_event")["flat_action_id"])
    res2 = b2.sync_grain_sales_card(1)
    assert res2["ok"] is True and res2["card_id"] == 1
    sems = {a.get("semantic_button") for a in b2.legal_actions()}
    assert sems == {"play_mode_event", "confirm_done"}
    b2.commit_action(next(a for a in b2.legal_actions() if a.get("ui_intent") == "confirm_done")["flat_action_id"])
    assert b2.state.get_card_location(1) == ts.CardLocation.HAND_USSR_KNOWN
    assert b2.summary()["decision_type"] == "SELECT_OP_MODE"
    assert b2.summary()["pending_op_card_id"] == 67


def test_read_grain_sales_stolen_card_ignores_self_and_us_hand(monkeypatch):
    """`_read_grain_sales_stolen_card` reads the real stolen card from zoomed center preview or floating dock,
    never returning #67 (Grain Sales itself), #6 (China Card), or a card already in US's own hand."""
    from scripts import play_vs_steam_ai as pvs

    dummy = np.zeros((640, 1024, 3), dtype=np.uint8)

    # Case 1: Zoomed center preview shows #31 (Red Scare/Purge)
    monkeypatch.setattr(pvs, "has_center_card_preview", lambda _f: True)
    monkeypatch.setattr(pvs, "ocr_roi", lambda _p, _f, _roi: [("RED SCARE / PURGE", 0.98, [0.50, 0.22]), ("All Operations cards...", 0.95, [0.50, 0.45])])
    monkeypatch.setattr(pvs, "read_floating_event_card", lambda _p, _f: (67, "Grain Sales to Soviets"))
    assert pvs._read_grain_sales_stolen_card(object(), dummy, us_hand_ids={21, 72}, pending_op_card_id=12) == 31

    # Case 2: No center preview; floating dock shows #67 (self) -> must NOT return 67; falls back to top_txt
    monkeypatch.setattr(pvs, "has_center_card_preview", lambda _f: False)
    monkeypatch.setattr(pvs, "ocr_roi", lambda _p, _f, _roi: [("MID WAR", 0.99, [0.40, 0.16])])
    assert pvs._read_grain_sales_stolen_card(object(), dummy, us_hand_ids={21, 72}, top_txt="Play Asia Scoring?") == 1
    assert pvs._read_grain_sales_stolen_card(object(), dummy, us_hand_ids={21, 72}, top_txt="Select Use For Event Card") is None

    # Case 3: Wrapped 2-line title sitting below artwork (y=0.38..0.44) surrounded by era boilerplate + long event body
    monkeypatch.setattr(
        pvs,
        "ocr_roi",
        lambda _p, _f, _roi: [
            ("MID WAR", 0.99, [0.42, 0.16]),
            ("3", 0.99, [0.34, 0.16]),
            ("CUBAN MISSILE", 0.98, [0.45, 0.39]),
            ("CRISIS*", 0.98, [0.45, 0.43]),
            ("Set the DEFCON level to 2. Any Coup Attempt by your opponent results in Global Thermonuclear War.", 0.95, [0.45, 0.54]),
        ],
    )
    assert pvs._read_grain_sales_stolen_card(object(), dummy, us_hand_ids={21, 72}) == 40


def test_lone_gunman_post_event_defcon_sync_prevents_defcon1_suicide(monkeypatch):
    """Exact T5 AR1 regression: US plays Lone Gunman (#62) ResolveEventFirst at DEFCON=3; USSR's free 1-Op
    coup drops live Steam top-bar DEFCON to 2. `_align_shadow_to_us_event` MUST sync DEFCON=2 from top bar
    before returning control to US SELECT_OP_MODE so AlphaStruggle never coups a battleground at DEFCON 2!"""
    from scripts import play_vs_steam_ai as pvs

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 5,
            "ar": 1,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": -4,
            "defcon": 3,
            "us_hand": [62, 33, 41, 45, 64],
            "preserve_existing": False,
        }
    )
    bridge.sync_board_countries({"57": [0, 1], "15": [0, 3], "7": [4, 0], "14": [0, 4]})
    # US plays #62 Lone Gunman -> ResolveEventFirst -> USSR now has 1-Op SELECT_OP_MODE
    bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("target_card_id") == 62)["flat_action_id"])
    bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("semantic_button") in ("play_mode_event", "play_mode_event_first"))["flat_action_id"])
    assert bridge.summary()["decision_player"] == "USSR"
    assert bridge.summary()["decision_type"] == "SELECT_OP_MODE"

    def _fake_req(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/propose_action"):
            acts = bridge.legal_actions()
            return {"proposal": {**acts[0], "side": bridge.summary()["decision_player"]}}
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(payload["flat_action_id"])}
        if url.endswith("/sync_scalars"):
            return bridge.sync_scalars(defcon=payload.get("defcon"))
        if url.endswith("/sync_board_countries"):
            return {"changed_countries": 0}
        raise AssertionError(f"Unexpected call: {url} {payload}")

    dummy = np.zeros((640, 1024, 3), dtype=np.uint8)
    monkeypatch.setattr(pvs, "_req", _fake_req)
    monkeypatch.setattr(pvs, "has_center_card_preview", lambda _f: True)
    # Steam live top-bar DEFCON already dropped to 2 from USSR's Lone Gunman coup!
    monkeypatch.setattr(pvs, "detect_defcon_from_top_bar", lambda _f: 2)

    ok = pvs._align_shadow_to_us_event(
        "http://hud",
        "http://mock",
        object(),
        dummy,
        {"57": [0.504, 0.586]},
        {"defcon": 2, "ar": 1, "active_side": "US"},
        bridge.summary(),
    )
    assert ok is True
    sh_after = bridge.summary()
    assert sh_after["decision_player"] == "US"
    assert sh_after["decision_type"] == "SELECT_OP_MODE"
    assert sh_after["defcon"] == 2, f"Shadow kept stale DEFCON={sh_after['defcon']} instead of syncing 2!"


def test_floating_and_modal_card_ocr_ignore_era_and_body_dilution(monkeypatch):
    """Both `read_floating_event_card` and `_match_card_from_ocr_boxes` must match wrapped card titles
    cleanly even when era banners ('MID WAR') and long event body text appear in the same OCR ROI."""
    from alpha_struggle.steam_bridge import playdek_ui as pui
    from scripts import play_vs_steam_ai as pvs

    dummy = np.zeros((640, 1024, 3), dtype=np.uint8)
    boxes = [
        ("MID WAR", 0.99, [0.74, 0.70]),
        ("2", 0.99, [0.71, 0.70]),
        ("PUPPET", 0.97, [0.74, 0.74]),
        ("GOVERNMENTS*", 0.97, [0.74, 0.76]),
        ("US may add 1 influence in 3 countries that currently contain no influence from either superpower.", 0.90, [0.74, 0.79]),
    ]
    monkeypatch.setattr(pui, "ocr_roi", lambda _p, _f, _roi: boxes)
    res_fl = pui.read_floating_event_card(object(), dummy)
    assert res_fl is not None and res_fl[0] == 66

    res_mod = pvs._match_card_from_ocr_boxes(boxes, min_score=0.68)
    assert res_mod is not None and res_mod[0] == 66


def test_cia_created_gamelog_parses_wrapped_ussr_reveals_all_7_cards():
    """Exact T1 Headline CIA Created* regression: wrapped 'USSRrevealsSocialist' + 'Governments' must parse
    as Socialist Governments (#7) — NEVER Puppet Governments (#66) — and recover all 7 revealed USSR cards!"""
    from scripts import play_vs_steam_ai as pvs

    lines = [
        "USSRHeadlinesNasser*",
        "USHeadlinesCIACreated*",
        "Event:ClACreated*",
        "USSRrevealsSocialist",
        "Governments",
        "USSRrevealsUN Intervention",
        "USSRrevealsEastEuropean",
        "Unrest",
        "USSRrevealsCapturedNazi",
        "Scientist*",
        "USSRrevealsFidel*",
        "USSRrevealsNATO*",
        "USSRrevealsRomanian",
    ]
    cids = pvs._extract_revealed_ussr_cards_from_gamelog(lines, us_hand_ids={103, 23, 17, 30, 1, 14, 20})
    assert 66 not in cids, f"Hallucinated Puppet Governments (#66): {cids}"
    assert set(cids) == {7, 32, 29, 18, 8, 21, 12}, f"Expected all 7 exact USSR cards, got {cids}"


def test_salt_take_button_matched_by_event_confirm_card():
    """SALT Negotiations (#43) right-side confirm button 'Take <Card>' must match `event_confirm_card`."""
    from alpha_struggle.steam_bridge.playdek_ui import match_event_choice_button

    btn = match_event_choice_button(
        [("Take The Voice of America", 0.98, [0.865, 0.420]), ("Pass", 0.97, [0.935, 0.726])],
        "event_confirm_card",
    )
    assert btn is not None and "Take" in btn[0]


def test_count_two_playdek_dice_reads_blue_and_red_dice_ignoring_noise():
    """Color-separated square-contour two-dice detector must accurately read US blue die=5 & USSR red die=2
    while ignoring thin colored UI noise bars (preventing 1/1 and 4/3 Realignment misreads)."""
    from alpha_struggle.steam_bridge.playdek_ui import count_two_playdek_dice
    from alpha_struggle.steam_bridge.perception import parse_die_rolls_from_text

    frame = np.full((640, 1024, 3), (45, 45, 45), dtype=np.uint8)
    # Thin colored noise bar with 1 hole in the upper-left modal header (must be ignored by square-aspect filter!)
    frame[180:194, 560:660] = (20, 40, 220)
    frame[185:189, 600:605] = (240, 240, 240)

    # Blue US die (65x65 square, ~4000px matching real Playdek 1024x640 Realignment dice) with 6 black pips
    # PLUS a left-panel Target Summary red [3] square distractor at x=0.35, y=0.38 (must be ignored!)
    frame[240:284, 355:399] = (25, 35, 220)
    cv2.circle(frame, (377, 262), 6, (245, 245, 245), -1)

    bx, by = 590, 293
    frame[by : by + 65, bx : bx + 65] = (220, 90, 20)
    for dx, dy in ((16, 15), (49, 15), (16, 32), (49, 32), (16, 50), (49, 50)):
        cv2.circle(frame, (bx + dx, by + dy), 5, (15, 15, 15), -1)

    # Red USSR die (65x65 square) with 2 crisp black pips
    rx, ry = 707, 293
    frame[ry : ry + 65, rx : rx + 65] = (25, 35, 220)
    for dx, dy in ((16, 16), (49, 49)):
        cv2.circle(frame, (rx + dx, ry + dy), 5, (15, 15, 15), -1)

    assert count_two_playdek_dice(frame, roller_side="US") == (6, 2)
    assert count_two_playdek_dice(frame, roller_side="USSR") == (2, 6)

    parsed = parse_die_rolls_from_text(["Result Summary", "US: 6 (+2) = 8", "USSR: 2 (+0) = 2"], needs_two_dice=True)
    assert (parsed.roller_die, parsed.opp_die) == (6, 2)


def test_import_board_state_preserves_space_attempts_across_turn_regression():
    """If shadow jumped early T1->T2 (clearing turn-local flags) and then re-imports T1 AR6,
    US's recorded Turn-1 Space Race attempt MUST be preserved so model never tries to Space #30 Decolonization twice."""
    from alpha_struggle.engine_loader import load_ts_engine
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge

    ts = load_ts_engine()
    bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
    bridge.state = ts.GameState()
    ts.Engine.init_game(bridge.state, 42)
    bridge.autosave_path = None
    bridge.macro_influence = False
    bridge.step_count = 10
    bridge.synced_turns = {"US": 1, "USSR": 1}
    bridge.history = []
    bridge._space_attempts_by_turn = {(1, "US"): 1}
    bridge._pre_select_card_snapshot = None
    bridge._pre_select_card_id = None
    bridge.model_update = 0
    bridge.model_label = "test"
    bridge.backend_kind = "test"
    bridge.device = "cpu"
    bridge.use_mcts = False

    # Simulate shadow prematurely advancing to Turn 2 (clearing persistent turn-local flags)
    bridge.state.turn = 2
    bridge.state.set_space_turns_used(ts.Player.US, 0)

    # Re-import T1 AR6 with US holding Defectors (#103) + Decolonization (#30)
    bridge.import_board_state(
        {
            "turn": 1,
            "ar": 6,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "us_space": 1,
            "ussr_space": 0,
            "defcon": 2,
            "us_hand": [103, 30],
        }
    )
    assert int(bridge.state.get_space_turns_used(ts.Player.US)) == 1
    assert bridge.state.has_flag(ts.EffectBits.SPACE_US_ATTEMPT_1)

    # Select Decolonization (#30): Resolution: SPACE must NOT be legal!
    sel_30 = next(a for a in bridge.legal_actions() if a.get("target_card_id") == 30)
    bridge.commit_action(sel_30["flat_action_id"])
    modes = [a["action_name"] for a in bridge.legal_actions()]
    assert not any("Resolution: SPACE" in m for m in modes), f"SPACE should be illegal on T1 AR6 after T1 AR2 space: {modes}"


def test_cancel_unavailable_space_rolls_back_decolonization_and_blocks_space():
    """If model selects #30 Decolonization intending to Space it, and Steam omits 'Space Race',
    cancel_unavailable_space() must return #30 to US's hand and mark US Space exhausted so model re-picks."""
    from alpha_struggle.engine_loader import load_ts_engine
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge

    ts = load_ts_engine()
    bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
    bridge.state = ts.GameState()
    ts.Engine.init_game(bridge.state, 42)
    bridge.autosave_path = None
    bridge.macro_influence = False
    bridge.step_count = 0
    bridge.synced_turns = {"US": 1, "USSR": 1}
    bridge.history = []
    bridge._space_attempts_by_turn = {}
    bridge._pre_select_card_snapshot = None
    bridge._pre_select_card_id = None
    bridge.model_update = 0
    bridge.model_label = "test"
    bridge.backend_kind = "test"
    bridge.device = "cpu"
    bridge.use_mcts = False

    bridge.import_board_state(
        {
            "turn": 1,
            "ar": 6,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "us_space": 1,
            "ussr_space": 0,
            "defcon": 2,
            "us_hand": [103, 30],
        }
    )
    sel_30 = next(a for a in bridge.legal_actions() if a.get("target_card_id") == 30)
    bridge.commit_action(sel_30["flat_action_id"])
    assert any("Resolution: SPACE" in a["action_name"] for a in bridge.legal_actions())

    res = bridge.cancel_unavailable_space()
    assert res["ok"] is True
    assert res["cancelled_card_id"] == 30
    assert res["summary"]["decision_player"] == "US"
    assert res["summary"]["decision_type"] == "SELECT_CARD"
    assert set(bridge.get_hand_ids("US")) == {30, 103}
    assert int(bridge.state.get_space_turns_used(ts.Player.US)) == 2

    # If Decolonization (#30) is checked again, SPACE is now permanently blocked for this turn!
    sel_30_again = next(a for a in bridge.legal_actions() if a.get("target_card_id") == 30)
    bridge.commit_action(sel_30_again["flat_action_id"])
    assert not any("Resolution: SPACE" in a["action_name"] for a in bridge.legal_actions())


def test_cmc_ussr_icon_zero_click_and_cancel_or_safe_pass(monkeypatch):
    """USSR's Cuban Missile Crisis (#40 -> CMC_ACTIVE_USSR on right side) must:
    (1) be recognized with 0 clicks in _sync_active_effect_icons,
    (2) execute real Steam icon->country->Commit when model cancels via West Germany (#7),
    (3) NEVER phantom-drain PointNode #7 when the icon is unavailable/read-only (commits PASS instead!).
    """
    import scripts.play_vs_steam_ai as pvs

    fake_frame = np.zeros((640, 1024, 3), dtype=np.uint8)
    right_cmc_slot = {"side": "right", "row": 1, "slot": 0, "click_xy": [0.983, 0.181], "sig": "right:r1:deadbeef00000040"}
    clicks: list[tuple[float, float, str]] = []
    committed: list[int] = []
    synced_payloads: list[dict] = []

    def fake_req(url, body=None, method="POST"):
        if url.endswith("/api/click_norm"):
            clicks.append((body["nx"], body["ny"], body["label"]))
            return {"ok": True}
        if url.endswith("/sync_active_effects"):
            synced_payloads.append(dict(body))
            return {"added": ["CMC_ACTIVE_USSR"], "cleared": []}
        if url.endswith("/commit_action"):
            committed.append(int(body["flat_action_id"]))
            return {"record": {"action_name": f"aid={body['flat_action_id']}", "vp": 15, "defcon": 2}}
        if url.endswith("/legal_actions"):
            return {
                "actions": [
                    {"flat_action_id": 123, "ui_intent": "country", "target_country_id": 7, "action_name": "PointNode #7 (West Germany)"},
                    {"flat_action_id": 208, "ui_intent": "confirm_done", "action_name": "CONFIRM_DONE / PASS"},
                ]
            }
        return {}

    monkeypatch.setattr(pvs, "_req", fake_req)
    monkeypatch.setattr(pvs, "has_center_card_preview", lambda f: False)
    monkeypatch.setattr(pvs, "has_modal_confirm_circle", lambda f: False)
    monkeypatch.setattr(pvs, "_has_colored_continue_btn", lambda f: False)
    monkeypatch.setattr(pvs, "_has_glowing_right_circle", lambda f: False)
    monkeypatch.setattr(pvs, "detect_camera_dy", lambda f: 0.0)
    monkeypatch.setattr(pvs, "detect_active_effect_icon_slots", lambda f: [right_cmc_slot])
    monkeypatch.setattr(pvs, "ocr_roi", lambda p, f, roi: [("Play Your Action Round", 0.99, [0.50, 0.09])])
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    # 1. USSR SelectCard #40 in history -> right CMC icon cached with 0 clicks & cmc_ussr=True!
    cache: dict[str, int] = {}
    pvs._sync_active_effect_icons(
        "http://127.0.0.1:8770",
        "http://127.0.0.1:8771",
        None,
        fake_frame,
        cache,
        [],
        shadow={"active_effects": [], "history": [{"side": "USSR", "action_name": "SelectCard #40 (Cuban Missile Crisis)"}]},
    )
    assert clicks == []
    assert cache[right_cmc_slot["sig"]] == 40
    assert synced_payloads[-1]["cmc_ussr"] is True

    # 2. Model proposes PointNode #7 (West Germany) & Steam enters interactive CMC cancel -> clicks icon, WG, Commit, commits 123!
    step = {"i": 0}

    def fake_cap(_u):
        step["i"] += 1
        return fake_frame

    def fake_ocr_cancel(_p, _f, roi):
        if step["i"] == 1:
            return [("Cancel", 0.99, [0.935, 0.727])] if roi[0] >= 0.70 else [("Remove 2 Influence from West Germany or Turkey", 0.99, [0.50, 0.09])]
        if step["i"] == 2:
            return [("Commit Your Decision", 0.99, [0.50, 0.09])]
        return [("Play Your Action Round", 0.99, [0.50, 0.09])]

    monkeypatch.setattr(pvs, "_capture_raw", fake_cap)
    monkeypatch.setattr(pvs, "ocr_roi", fake_ocr_cancel)
    prop_wg = {"flat_action_id": 123, "ui_intent": "country", "target_country_id": 7, "target_country_name": "West Germany"}
    ok = pvs._execute_cmc_cancel_or_pass(
        "http://127.0.0.1:8770",
        "http://127.0.0.1:8771",
        None,
        fake_frame,
        {"7": [0.431, 0.177]},
        prop_wg,
        cache,
    )
    assert ok is True
    assert committed == [123]
    assert [lbl for _, _, lbl in clicks] == ["Open CMC Cancel Prompt", "Cancel CMC West Germany", "Commit CMC Cancel"]

    # 3. If #40 icon is missing/read-only on Steam -> MUST commit PASS (208), NEVER phantom-drain 123!
    clicks.clear()
    committed.clear()
    monkeypatch.setattr(pvs, "detect_active_effect_icon_slots", lambda f: [])
    ok_fb = pvs._execute_cmc_cancel_or_pass(
        "http://127.0.0.1:8770",
        "http://127.0.0.1:8771",
        None,
        fake_frame,
        {"7": [0.431, 0.177]},
        prop_wg,
        cache,
    )
    assert ok_fb is True
    assert committed == [208]
    assert clicks == []


def test_extract_gamelog_exact_countries_preserves_north_korea_3_7():
    """Playdek Game Log lines like `USSR+4inNorthKorea[3][7]` and wrapped `[1][1]` must parse into exact
    country influence pairs so fuzzy map-tile OCR never downgrades North Korea 3/7 -> 3/6."""
    import scripts.play_vs_steam_ai as pvs

    lines = [
        "Turn3,USSRAR2",
        "The China Card",
        "Place Influence(4Ops):",
        "USSR+4inNorthKorea[3][7]",
        "USSR+1inIndia[2][3]",
        "USSR-1inYugoslavia[O][o]",
        "USSR+1inWestGermany",
        "[1][1]",
    ]
    exact = pvs._extract_gamelog_exact_countries(lines)
    assert exact[43] == (3, 7)
    assert exact[33] == (2, 3)
    assert exact[18] == (0, 0)
    assert exact[7] == (1, 1)


def test_read_board_countries_2048x1280_and_preserves_7_when_ocr_misreads_1(monkeypatch):
    """At native 2048x1280 Retina resolution, tile cropping must scale 2x cleanly, and when OCR returns
    a physically impossible digit (e.g. '1' on solid-red USSR-controlled North Korea 3/7, stab=3),
    read_board_countries_from_frame must preserve existing_board's valid (3, 7) instead of clamping to (3, 6)."""
    import scripts.import_steam_state as iss

    frame = np.full((1280, 2048, 3), (60, 80, 90), dtype=np.uint8)
    nx, ny = 0.876, 0.2734
    px, py = int(round(nx * 2048)), int(round(ny * 1280))
    # Left half: uncontrolled US white tile with blue ink (3); Right half: USSR-controlled solid red tile (7)
    frame[py - 6 : py + 30, px - 38 : px] = (235, 235, 235)
    frame[py + 2 : py + 20, px - 26 : px - 12] = (200, 80, 30)  # blue ink inside white tile
    frame[py - 6 : py + 30, px : px + 38] = (25, 30, 195)  # solid crimson red controlled tile
    frame[py + 2 : py + 20, px + 12 : px + 26] = (40, 220, 235)  # yellow digit inside red tile

    monkeypatch.setattr(iss, "detect_camera_dy", lambda _f: 0.0)
    # Simulate RapidOCR reading US=3 cleanly but misreading USSR yellow '7' as '1'
    monkeypatch.setattr(iss, "_ocr_tile_digit", lambda _p, _patch, side, is_controlled=None: 3 if side == "US" else 1)

    board = iss.read_board_countries_from_frame(
        perceptor=None,
        frame=frame,
        countries={"43": [nx, ny]},
        existing_board={43: (3, 7)},
    )
    assert board[43] == (3, 7), f"Expected preserved (3, 7), got {board[43]}"


def test_sync_observed_hand_replenishes_opp_known_cards():
    """After a Turn 3 discard reshuffle (or CIA Created reveal), ts_engine can place USSR's shadow hand
    in HAND_USSR_KNOWN. Syncing US's observed hand must replenish USSR for cards stolen from BOTH
    HAND_USSR_UNKNOWN and HAND_USSR_KNOWN so USSR never shrinks from 8 -> 4 cards and skips AR4-AR6."""
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge, _get_ts

    ts = _get_ts()
    b = ShadowEngineBridge.__new__(ShadowEngineBridge)
    b.model = None
    b.device = "cpu"
    b.obs_features = None
    b.mcts_sims = 0
    b._searcher = None
    b.autosave_path = None
    b._space_attempts_by_turn = {}
    b.synced_turns = {"US": 0, "USSR": 0}
    b._pre_select_card_snapshot = None
    b._pre_select_card_id = None
    b.model_update = 0
    b.model_label = "test"
    b.checkpoint_path = None
    b.backend_kind = "test"
    b.use_mcts = False
    b.macro_influence = False
    b.reset()

    b.import_board_state(
        {
            "turn": 2,
            "ar": 6,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "us_hand": [33, 34],
            "discard_pile": [1, 5, 8, 9, 12, 17, 20, 23, 24, 28, 31, 35],
            "removed_pile": [4, 7, 11, 13, 14, 15, 21, 22, 26, 36],
            "vp": -4,
            "defcon": 4,
            "china_card_holder": "US",
            "china_card_playable": True,
        }
    )
    # Finish T2 AR6 US play (#34 Nuclear Test Ban for 4 Ops Influence) -> Turn 3 deal
    b.commit_action(33)
    b.commit_action(112)
    for _ in range(4):
        b.commit_action(b.legal_actions()[0]["flat_action_id"])
    if b.waiting_for_die_roll():
        b.commit_die_roll(1)

    ussr_before = b.get_hand_ids("USSR")
    assert len(ussr_before) == 8
    # Confirm ts_engine put dealt T3 USSR cards in HAND_USSR_KNOWN and overlap 4 of them in US's observed hand
    overlap = ussr_before[:4]
    us_non_overlap = [c for c in b.get_hand_ids("US") if c not in overlap][:4]
    res = b.sync_observed_hand("US", overlap + us_non_overlap)

    assert len(res["swapped_from_opp"]) == 4
    assert len(b.get_hand_ids("US")) == 8
    assert len(b.get_hand_ids("USSR")) == 8
    assert set(b.get_hand_ids("US")).isdisjoint(set(b.get_hand_ids("USSR")))


def test_read_top_hud_rejects_zero_vp_on_colored_box(monkeypatch):
    """A solid red (USSR) or blue (US) VP box can never be VP=0 (Playdek VP=0 is neutral grey EVEN).
    Misreading '6' as '0' on a solid red box at 2048x1280 must NOT emit vp=0."""
    from alpha_struggle.steam_bridge import playdek_ui as pui

    # Synthetic 2048x1280 frame with a solid red USSR VP box
    frame = np.full((1280, 2048, 3), (40, 40, 40), dtype=np.uint8)
    vp_x0 = pui._scale_center_x(0.422, 2048, 1280)
    vp_x1 = pui._scale_center_x(0.483, 2048, 1280)
    frame[int(0.005 * 1280) : int(0.075 * 1280), int(vp_x0 * 2048) : int(vp_x1 * 2048)] = (30, 30, 190)  # solid red

    class _FakePerceptor:
        def _get_ocr(self):
            # Fallback crop reads "6" cleanly
            return lambda _img: ([([[0, 0], [10, 0], [10, 10], [0, 10]], "6", 0.99)], None)

    monkeypatch.setattr(pui, "detect_defcon_from_top_bar", lambda _f: 3)
    # Wide strip misreads "6" as "0" on left half
    monkeypatch.setattr(
        pui,
        "ocr_roi",
        lambda _p, _f, _roi: [("0", 0.9, (vp_x0 + 0.01, 0.025)), ("03", 0.95, (0.52, 0.025))],
    )
    hud = pui.read_top_hud(_FakePerceptor(), frame)
    assert hud["vp"] == -6
    assert hud["turn"] == 3

    # Even if fallback also returns "0" on a solid red box, vp must be None (never 0!)
    class _FakePerceptorZero:
        def _get_ocr(self):
            return lambda _img: ([([[0, 0], [10, 0], [10, 10], [0, 10]], "0", 0.99)], None)

    hud_zero_err = pui.read_top_hud(_FakePerceptorZero(), frame)
    assert hud_zero_err["vp"] is None

    # Neutral grey box with "0" legitimately returns vp == 0
    frame_even = np.full((1280, 2048, 3), (95, 95, 95), dtype=np.uint8)
    hud_even = pui.read_top_hud(_FakePerceptorZero(), frame_even)
    assert hud_even["vp"] == 0


def test_gamelog_tab_matches_ssrar_dropped_leading_u(monkeypatch):
    """Bottom Game Log bar OCR like 'Turn2,SSRAR6' (dropped leading 'U') must match T2 USSR AR6
    without colliding with 'Turn2,USAR6'."""
    import scripts.play_vs_steam_ai as pvs

    clicked: list[tuple[float, float]] = []
    frame = np.zeros((1280, 2048, 3), dtype=np.uint8)

    monkeypatch.setattr(pvs, "_capture_raw", lambda _url: frame)
    monkeypatch.setattr(pvs, "_ensure_gamelog_popups_closed", lambda *_a, **_kw: 0)
    monkeypatch.setattr(pvs, "_find_opened_gamelog_popup_xspan", lambda _f, cx: (cx - 0.09, cx + 0.09))
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        pvs,
        "_req",
        lambda url, body=None, method="POST": (
            clicked.append((float(body["nx"]), float(body["ny"]))) if isinstance(body, dict) and "nx" in body else None
        )
        or {"ok": True},
    )

    def _fake_ocr_roi(_p, _f, roi):
        if roi[1] >= 0.90:
            return [
                ("Turn2,USAR5", 0.9, (0.405, 0.956)),
                ("Turn2,SSRAR6", 0.9, (0.609, 0.956)),
                ("Turn2,USAR6", 0.9, (0.799, 0.956)),
                ("FiveYearPlan", 0.9, (0.598, 0.985)),
            ]
        # Opened Game Log popup lines
        return [
            ("Turn2,USSRAR6", 0.95, (0.60, 0.74)),
            ("FiveYearPlan", 0.95, (0.60, 0.78)),
            ("PlaceInfluence(3Ops):", 0.95, (0.60, 0.82)),
        ]

    monkeypatch.setattr(pvs, "ocr_roi", _fake_ocr_roi)
    lines = pvs._read_latest_ussr_gamelog("http://fake", None, frame, turn=2, ar=6)
    assert lines is not None
    assert any("FiveYearPlan" in ln for ln in lines)
    # Must have clicked the Turn2,SSRAR6 tab (~0.609), NOT Turn2,USAR6 (~0.799)!
    assert clicked and abs(clicked[0][0] - 0.609) < 0.02


def test_read_top_hud_recovers_trailing_digit_drop_and_21_vp(monkeypatch):
    """When wide-strip OCR drops the trailing digit of '18' -> '1' or leading digit of '21' -> '1',
    read_top_hud's 48px BGR fallback must recover 18 (and clamp 21 -> 20)."""
    from alpha_struggle.steam_bridge import playdek_ui as pui

    frame = np.full((1280, 2048, 3), (40, 40, 40), dtype=np.uint8)
    vp_x0 = pui._scale_center_x(0.422, 2048, 1280)
    vp_x1 = pui._scale_center_x(0.483, 2048, 1280)
    frame[int(0.005 * 1280) : int(0.075 * 1280), int(vp_x0 * 2048) : int(vp_x1 * 2048)] = (195, 110, 30)  # solid blue US

    monkeypatch.setattr(pui, "detect_defcon_from_top_bar", lambda _f: 3)
    monkeypatch.setattr(
        pui,
        "ocr_roi",
        lambda _p, _f, _roi: [("1", 0.99, (vp_x0 + 0.01, 0.025)), ("5", 0.8, (0.52, 0.025))],
    )

    class _FakeP18:
        def _get_ocr(self):
            return lambda _img: ([([[0, 0], [10, 0], [10, 10], [0, 10]], "18", 0.99)], None)

    assert pui.read_top_hud(_FakeP18(), frame)["vp"] == 18

    class _FakeP21:
        def _get_ocr(self):
            return lambda _img: ([([[0, 0], [10, 0], [10, 10], [0, 10]], "21", 0.99)], None)

    assert pui.read_top_hud(_FakeP21(), frame)["vp"] == 20


def test_ussr_salt_headline_discard_pick_not_full_hand_reveal():
    """SALT Negotiations* 'USSRrevealsABMTreaty' is a 1-card discard pickup, NOT a full-hand reveal
    (like CIA Created*), and must parse as paired card #57 (ABM Treaty)."""
    import scripts.play_vs_steam_ai as pvs

    lines = [
        "DEFCONimprovesto4",
        "PlaceInfluence(4Ops):",
        "US+3 inCuba[3][3]",
        "Event:SALTNegotiations*",
        "DEFCONimprovesto5",
        "USSRrevealsABMTreaty",
        "SALT Negotiations*isnowin",
    ]
    assert pvs._extract_revealed_ussr_cards_from_gamelog(lines, us_hand_ids=set()) == []
    assert pvs._extract_paired_card_from_gamelog(lines, excluded_ids={43}) == 57


def test_window_owner_guard_rejects_antigravity_and_non_game_apps():
    """find_twilight_window / SafeActuator must NEVER match or click IDEs, browsers, or terminals
    whose window title contains 'Twilight Struggle' (e.g. Antigravity 'Twilight Struggle RL Training')."""
    import pytest
    from alpha_struggle.steam_bridge.window_io import SafeActuator, WindowRect, is_twilight_game_owner

    assert is_twilight_game_owner("Twilight Struggle") is True
    assert is_twilight_game_owner("TwilightStruggle") is True
    assert is_twilight_game_owner("TwilightStruggle.exe") is True
    assert is_twilight_game_owner("Antigravity") is False
    assert is_twilight_game_owner("Google Chrome") is False
    assert is_twilight_game_owner("Cursor") is False
    assert is_twilight_game_owner("Steam Helper") is False
    assert is_twilight_game_owner("Terminal") is False
    assert is_twilight_game_owner("") is False

    act = SafeActuator(dry_run=False, click_delay=0.0)
    bad_rect = WindowRect(x=0, y=66, width=1512, height=841, title="Twilight Struggle RL Training", owner="Antigravity")
    with pytest.raises(RuntimeError, match="Refused to click non-game window"):
        act.click_norm(bad_rect, 0.5, 0.5, label="Should Never Click")
    with pytest.raises(RuntimeError, match="Refused to drag non-game window"):
        act.drag_norm(bad_rect, 0.8, 0.9, 0.2, 0.9, label="Should Never Drag")


def test_exit_current_game_never_clicks_on_unknown_screen(monkeypatch):
    """When screen classification returns 'unknown', exit_current_game must NEVER move/click the mouse."""
    from alpha_struggle.steam_bridge import playdek_menu as pm

    clicks: list[tuple[float, float, str]] = []
    monkeypatch.setattr(pm, "_http_json", lambda _url, body=None, method="POST": {"ok": True})
    monkeypatch.setattr(pm, "_capture_raw", lambda _url: np.zeros((640, 1024, 3), dtype=np.uint8))
    monkeypatch.setattr(pm, "detect_playdek_screen", lambda _p, _f: ("unknown", []))
    monkeypatch.setattr(pm, "_click", lambda _u, nx, ny, label: clicks.append((nx, ny, label)) or {"ok": True})
    monkeypatch.setattr(pm.time, "sleep", lambda _s: None)

    ok = pm.exit_current_game("http://fake", None, max_steps=10, log_fn=lambda _m: None)
    assert ok is False
    assert clicks == []


def test_ussr_un_intervention_paired_marshall_plan_coup_cancels_event(monkeypatch):
    """When USSR plays #32 UN Intervention paired with #23 Marshall Plan to Coup Pakistan,
    Playdek's coup_result modal only shows Marshall Plan while the bottom Game Log bar shows
    'UN Intervention'. Detecting and replaying #32 UN Intervention must cancel Marshall Plan's
    US Event so MARSHALL_PLAN_PLAYED stays False (preventing a later phantom NATO_ACTIVE)."""
    import scripts.play_vs_steam_ai as pvs
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge, _get_ts

    frame = np.zeros((1280, 2048, 3), dtype=np.uint8)
    monkeypatch.setattr(
        pvs,
        "ocr_roi",
        lambda _p, _f, _roi: [
            ("Turn2,Headline", 0.9, (0.40, 0.956)),
            ("Turn2,USSRAR1", 0.9, (0.60, 0.956)),
            ("UN Intervention", 0.9, (0.60, 0.985)),
        ],
    )
    assert (
        pvs._detect_un_intervention_for_ussr_modal(
            object(), frame, turn=2, ar=1, modal_lines=["COUP ATTEMPT IN PAKISTAN", "MARSHALL PLAN"]
        )
        is True
    )

    # Now replay the full UN Intervention + Marshall Plan Coup Pakistan into real ts_engine!
    ts = _get_ts()
    bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
    bridge.state = ts.GameState()
    ts.Engine.init_game(bridge.state, 42)
    bridge.autosave_path = None
    bridge.macro_influence = False
    bridge.step_count = 0
    bridge.synced_turns = {"US": 2, "USSR": 2}
    bridge.history = []
    bridge.model_update = 0
    bridge.model_label = "test"
    bridge.backend_kind = "test"
    bridge.device = "cpu"
    bridge.use_mcts = False
    bridge._space_attempts_by_turn = {}
    bridge._pre_select_card_snapshot = None
    bridge._pre_select_card_id = None

    bridge.import_board_state(
        {
            "turn": 2,
            "ar": 1,
            "phase": "ACTION_ROUND",
            "decision_player": "USSR",
            "vp": 1,
            "defcon": 5,
            "us_hand": [5, 10, 22, 105],
        }
    )
    bridge.state.set_country(32, 2, 0)  # Pakistan with US influence

    def _fake_req(url: str, body=None, method="POST"):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(body["side"], body["card_id"], force_from_opp=bool(body.get("force_from_opp")))
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(body["flat_action_id"])}
        if url.endswith("/commit_die_roll"):
            return {"record": bridge.commit_die_roll(body["roller_die"], body.get("opp_die", 0))}
        if url.endswith("/sync_active_effects"):
            return bridge.sync_active_effects(
                active_card_ids=list(body.get("active_card_ids") or []),
                clear_missing=bool(body.get("clear_missing", True)),
                clear_flags=list(body.get("clear_flags") or []),
            )
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req)
    ok = pvs._sync_ussr_from_gamelog_lines(
        "http://fake-engine",
        ["COUP ATTEMPT IN PAKISTAN", "MARSHALL PLAN", "Event: UN Intervention", "USSR plays Marshall Plan"],
        bridge.summary(),
        modal_card_id=32,
        modal_mode="coup",
        modal_country_id=32,
        modal_die=4,
    )
    assert ok is True
    s = bridge.summary()
    assert s["decision_player"] == "US"
    assert s["decision_type"] == "SELECT_CARD"
    assert int(s.get("resolving_card_id", 0)) == 0
    assert s["defcon"] == 4
    assert "MARSHALL_PLAN_PLAYED" not in set(s.get("active_effects") or [])
    assert not bridge.state.has_flag(ts.EffectBits.MARSHALL_PLAN_PLAYED)


def test_grain_sales_stolen_card_prefers_top_prompt_and_dock_never_bare_map(monkeypatch):
    """When Grain Sales (#67) shows 'Play Central America Scoring?' with no center preview,
    _read_grain_sales_stolen_card must read #37 from top_txt / floating dock and NEVER scan
    the bare world map (where 'Pakistan'+'India' used to false-match #24 Indo-Pakistani War)."""
    import scripts.play_vs_steam_ai as pvs

    frame = np.zeros((1280, 2048, 3), dtype=np.uint8)
    monkeypatch.setattr(pvs, "has_center_card_preview", lambda _f: False)
    # If bare map were scanned, it would return Pakistan + India -> Indo-Pakistani War (#24)!
    monkeypatch.setattr(
        pvs,
        "ocr_roi",
        lambda _p, _f, _roi: [("Pakistan", 0.9, (0.65, 0.39)), ("India", 0.9, (0.70, 0.42))],
    )
    monkeypatch.setattr(pvs, "read_floating_event_card", lambda _p, _f: (37, "Central America Scoring"))

    assert (
        pvs._read_grain_sales_stolen_card(
            None, frame, us_hand_ids=set(), top_txt="us headline play central america scoring? e.genmany poland"
        )
        == 37
    )
    assert pvs._read_grain_sales_stolen_card(None, frame, us_hand_ids=set(), top_txt="") == 37


def test_exact_short_cards_che_maps_to_107():
    """'Che' must map to #107 (Che), never #105 (Special Relationship)."""
    import scripts.play_vs_steam_ai as pvs

    hit = pvs._safe_match_card("Che")
    assert hit is not None and hit[0] == 107 and hit[1] == "Che"
    assert pvs._safe_match_card("NATO")[0] == 21
    assert pvs._safe_match_card("OPEC")[0] == 61


def test_country_aliases_and_event_candidate_card_ids():
    """Verify African country aliases and event-card region candidate mappings match real IDs."""
    import scripts.play_vs_steam_ai as pvs
    from alpha_struggle.steam_bridge.playdek_ui import get_event_candidate_countries
    from alpha_struggle.steam_bridge.shadow_sync import COUNTRIES_BY_ID

    assert pvs.match_country_name("W. African States") == 49
    assert pvs.match_country_name("SE African States") == 61
    assert pvs.match_country_name("Sudan") == 51
    assert pvs.match_country_name("Zimbabwe") == 60

    fake_coords = {str(cid): [0.5, 0.4] for cid in range(84)}
    # #63 Colonial Rear Guards -> Africa + SE Asia only
    c63 = get_event_candidate_countries(63, fake_coords)
    assert all(
        str(COUNTRIES_BY_ID[c]["region"]).lower() == "africa"
        or "southeast asia" in [s.lower() for s in COUNTRIES_BY_ID[c].get("subregions", [])]
        for c in c63
    )
    # #70 OAS Founded -> Central + South America only
    c70 = get_event_candidate_countries(70, fake_coords)
    assert all(str(COUNTRIES_BY_ID[c]["region"]).lower() in ("central america", "south america") for c in c70)
    # #88 Marine Barracks Bombing -> Middle East only
    c88 = get_event_candidate_countries(88, fake_coords)
    assert all(str(COUNTRIES_BY_ID[c]["region"]).lower() == "middle east" for c in c88)
    # #96 Tear Down this Wall & #99 Pershing II Deployed -> Europe only
    for cid in (96, 99):
        c_eu = get_event_candidate_countries(cid, fake_coords)
        assert all(str(COUNTRIES_BY_ID[c]["region"]).lower() == "europe" for c in c_eu)


def test_restore_map_pan_returns_false_when_locked_and_true_when_centered(monkeypatch):
    """`_restore_map_pan` must return False if a modal locks the camera (so caller keeps
    `pending_camera_restore` armed until Banner Continue clears) and True once centered."""
    import scripts.play_vs_steam_ai as pvs

    dummy = np.zeros((640, 1024, 3), dtype=np.uint8)
    monkeypatch.setattr(pvs, "_capture_raw", lambda _url: dummy)
    monkeypatch.setattr(pvs, "_drag_norm", lambda *_a, **_kw: True)
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    # Case 1: Map locked behind Die Preview modal -> dy never improves -> returns False
    monkeypatch.setattr(pvs, "detect_camera_dy", lambda _f: -0.079)
    assert pvs._restore_map_pan("http://fake", "up") is False

    # Case 2: Map unlocked after Banner Continue -> dy converges to 0 -> returns True
    dys = iter([-0.079, -0.004])
    monkeypatch.setattr(pvs, "detect_camera_dy", lambda _f: next(dys, -0.004))
    assert pvs._restore_map_pan("http://fake", "up") is True


def test_align_shadow_to_us_event_drains_ussr_headline_substep_che_to_voa(monkeypatch):
    """When USSR's higher-Ops Headline (#107 Che) is still on an optional 2nd-coup POINT_NODE substep
    in shadow while Steam has already moved to US's Headline (#74 The Voice of America),
    _align_shadow_to_us_event must commit USSR's CONFIRM_DONE/PASS and hand off directly to US!"""
    import scripts.play_vs_steam_ai as pvs

    state = {"step": 0}

    def _fake_req(url: str, body=None, method="POST"):
        if url.endswith("/summary"):
            if state["step"] == 0:
                return {
                    "phase": "HEADLINE",
                    "decision_player": "USSR",
                    "decision_type": "POINT_NODE",
                    "resolving_card_id": 107,
                    "us_hand": [],
                    "countries": {},
                }
            return {
                "phase": "HEADLINE",
                "decision_player": "US",
                "decision_type": "POINT_NODE",
                "resolving_card_id": 74,
                "us_hand": [],
                "countries": {},
            }
        if url.endswith("/legal_actions"):
            return {
                "actions": [
                    {"flat_action_id": 150, "ui_intent": "country", "action_name": "PointNode #70"},
                    {"flat_action_id": 208, "ui_intent": "confirm_done", "action_name": "CONFIRM_DONE / PASS"},
                ]
            }
        if url.endswith("/commit_action"):
            assert body["flat_action_id"] == 208  # Must choose CONFIRM_DONE/PASS over a 2nd coup!
            state["step"] = 1
            return {"record": {"action_name": "CONFIRM_DONE / PASS"}}
        return {"ok": True}

    dummy = np.zeros((640, 1024, 3), dtype=np.uint8)
    monkeypatch.setattr(pvs, "_req", _fake_req)
    monkeypatch.setattr(pvs, "has_center_card_preview", lambda _f: False)
    monkeypatch.setattr(pvs, "has_modal_confirm_circle", lambda _f: False)
    monkeypatch.setattr(pvs, "_has_colored_continue_btn", lambda _f: False)
    monkeypatch.setattr(pvs, "read_board_countries_from_frame", lambda *_a, **_kw: {})

    ok = pvs._align_shadow_to_us_event(
        "http://hud",
        "http://eng",
        None,
        dummy,
        {},
        {"turn": 5, "ar": 0},
        {"phase": "HEADLINE", "decision_player": "USSR", "decision_type": "POINT_NODE", "resolving_card_id": 107, "us_hand": []},
    )
    assert ok is True
    assert state["step"] == 1


def test_cia_reveal_preserve_min_size_era_filter_war_modal_and_lrag():
    """Verify: (1) preserve_min_size=True prevents partial CIA Created* reveals from shrinking USSR's hand;
    (2) 'Arab-lsraeli War' OCR typo classifies as 'war_result' (not 'generic_summary');
    (3) _era_excluded_card_ids blocks Mid War (#41 Nuclear Subs) on T1-T3 and Late War (#82) on T1-T7;
    (4) 'lrag' / 'irag' match #24 Iraq."""
    import scripts.play_vs_steam_ai as pvs
    from alpha_struggle.steam_bridge.playdek_ui import classify_playdek_modal
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge, _get_ts

    # 1. Partial USSR reveal must NOT shrink USSR's hand from 8 -> 6
    ts = _get_ts()
    b = ShadowEngineBridge.__new__(ShadowEngineBridge)
    b.state = ts.GameState()
    ts.Engine.init_game(b.state, 42)
    b.autosave_path = None
    b.macro_influence = False
    b.step_count = 0
    b.synced_turns = {"US": 1, "USSR": 1}
    b.history = []
    b.model_update = 0
    b.model_label = "test"
    b.backend_kind = "test"
    b.device = "cpu"
    b.use_mcts = False
    b._space_attempts_by_turn = {}
    b._pre_select_card_snapshot = None
    b._pre_select_card_id = None

    assert len(b.get_hand_ids("USSR")) == 8
    us_ids = set(b.get_hand_ids("US"))
    partial_six = [c for c in (9, 19, 32, 29, 7, 30, 14, 16, 20, 21) if c not in us_ids][:6]
    b.sync_observed_hand("USSR", partial_six, mark_known=True, preserve_min_size=True)
    assert len(b.get_hand_ids("USSR")) == 8
    assert set(partial_six).issubset(set(b.get_hand_ids("USSR")))

    # 2. Arab-lsraeli War modal classifies as war_result
    assert classify_playdek_modal(["Arab-lsraeli War", "Result Summary", "Defeat"]) == "war_result"
    assert classify_playdek_modal(["War in Israel", "Result Summary", "Victory"]) == "war_result"

    # 3. Era filter blocks Mid/Late War on T1-T3 and Late War on T4-T7
    excl_t1 = pvs._era_excluded_card_ids(1)
    assert 41 in excl_t1  # Nuclear Subs (Mid War)
    assert 82 in excl_t1  # Iranian Hostage Crisis (Late War)
    assert 21 not in excl_t1  # NATO (Early War)
    excl_t5 = pvs._era_excluded_card_ids(5)
    assert 41 not in excl_t5
    assert 82 in excl_t5

    # 4. Iraq OCR typo alias
    assert pvs.match_country_name("lrag") == 24
    assert pvs.match_country_name("irag") == 24


def test_read_top_hud_trusts_48px_bgr_over_wide_strip_misread(monkeypatch):
    """48px BGR VP-digit crop must override wide-strip misreads even when digits share no character
    (e.g. wide strip reads '7' for '16' or '12', or misreads '18' for '16'), while keeping wide-strip
    only as fallback when 48px BGR returns nothing."""
    from alpha_struggle.steam_bridge import playdek_ui as pui

    frame = np.full((1280, 2048, 3), (40, 40, 40), dtype=np.uint8)
    vp_x0 = pui._scale_center_x(0.422, 2048, 1280)
    vp_x1 = pui._scale_center_x(0.483, 2048, 1280)
    frame[int(0.005 * 1280) : int(0.075 * 1280), int(vp_x0 * 2048) : int(vp_x1 * 2048)] = (195, 110, 30)  # solid blue US

    monkeypatch.setattr(pui, "detect_defcon_from_top_bar", lambda _f: 3)
    # Wide strip misreads "16" as "7" (zero digit overlap!)
    monkeypatch.setattr(
        pui,
        "ocr_roi",
        lambda _p, _f, _roi: [("7", 0.90, (vp_x0 + 0.01, 0.025)), ("04", 0.95, (0.52, 0.025))],
    )

    class _FakeP16:
        def _get_ocr(self):
            return lambda _img: ([([[0, 0], [10, 0], [10, 10], [0, 10]], "16", 0.999)], None)

    assert pui.read_top_hud(_FakeP16(), frame)["vp"] == 16

    # Wide strip reads wrong 2-digit "18", 48px BGR reads "12" cleanly -> trust 48px BGR
    monkeypatch.setattr(
        pui,
        "ocr_roi",
        lambda _p, _f, _roi: [("18", 0.85, (vp_x0 + 0.01, 0.025)), ("05", 0.95, (0.52, 0.025))],
    )

    class _FakeP12:
        def _get_ocr(self):
            return lambda _img: ([([[0, 0], [10, 0], [10, 10], [0, 10]], "12", 0.998)], None)

    assert pui.read_top_hud(_FakeP12(), frame)["vp"] == 12

    # If 48px BGR returns empty, keep wide-strip fallback
    class _FakePEmpty:
        def _get_ocr(self):
            return lambda _img: ([], None)

    assert pui.read_top_hud(_FakePEmpty(), frame)["vp"] == 18


def test_ussr_gamelog_place_influence_ignores_event_country_lines(monkeypatch):
    """When USSR plays a US-event card for PlaceInfluence (e.g. #68 John Paul II Elected Pope*),
    automatic Event +/- lines (`USSR-2inPoland`, `US+1inPoland`) before or after `PlaceInfluence`
    must NOT hijack the Ops placement targets (`USSR +2 in India`)."""
    import scripts.play_vs_steam_ai as pvs

    committed_countries: list[int] = []
    stage = {"dt": "SELECT_CARD"}

    def _fake_req(url, body=None, method="POST"):
        if url.endswith("/summary"):
            return {
                "phase": "ACTION_ROUND",
                "turn": 6,
                "ar": 3,
                "decision_player": "USSR" if stage["dt"] != "DONE" else "US",
                "decision_type": stage["dt"],
                "resolving_card_id": 0,
                "pending_op_card_id": 68,
                "us_hand": [],
                "active_effects": [],
                "defcon": 2,
                "vp": 16,
                "waiting_for_die": None,
                "is_terminal": False,
            }
        if url.endswith("/ensure_card_in_hand"):
            return {"ok": True}
        if url.endswith("/legal_actions"):
            if stage["dt"] == "SELECT_CARD":
                return {"actions": [{"flat_action_id": 1, "target_card_id": 68, "action_name": "SelectCard #68"}]}
            if stage["dt"] == "SELECT_PLAY_MODE":
                return {"actions": [{"flat_action_id": 2, "semantic_button": "play_mode_ops_influence", "action_name": "OPS_INFLUENCE"}]}
            if stage["dt"] == "POINT_NODE":
                return {
                    "actions": [
                        {"flat_action_id": 15, "target_country_id": 15, "action_name": "PointNode #15 (Poland)"},
                        {"flat_action_id": 33, "target_country_id": 33, "action_name": "PointNode #33 (India)"},
                    ]
                }
            return {"actions": []}
        if url.endswith("/commit_action"):
            fid = body["flat_action_id"]
            if fid == 1:
                stage["dt"] = "SELECT_PLAY_MODE"
                return {"record": {"action_name": "SelectCard #68", "vp": 16, "defcon": 2}}
            if fid == 2:
                stage["dt"] = "POINT_NODE"
                return {"record": {"action_name": "OPS_INFLUENCE", "vp": 16, "defcon": 2}}
            committed_countries.append(fid)
            if len(committed_countries) >= 2:
                stage["dt"] = "DONE"
            return {"record": {"action_name": f"PointNode #{fid}", "vp": 16, "defcon": 2}}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req)
    jp_lines_event_first = [
        "Turn 6,USSRAR3",
        "John Paulll Elected Pope*",
        "Event:JohnPaulllElected",
        "Pope*",
        "USSR-2inPoland[0][1]",
        "US+1inPoland[1][1]",
        "JohnPaulllElectedPope*is",
        "nowinplay.",
        "PlaceInfluence(2Ops):",
        "USSR +2 in India[0][2]",
    ]
    shadow_init = _fake_req("/summary")
    pvs._sync_ussr_from_gamelog_lines("http://fake", jp_lines_event_first, shadow_init)
    assert committed_countries == [33, 33]  # India x2, never Poland (#15)!

    # Also test OPS_FIRST ordering where Event: appears AFTER PlaceInfluence
    committed_countries.clear()
    stage["dt"] = "SELECT_CARD"
    jp_lines_ops_first = [
        "Turn 6,USSRAR3",
        "John Paulll Elected Pope*",
        "PlaceInfluence(2Ops):",
        "USSR +2 in India[0][2]",
        "Event:JohnPaulllElected",
        "USSR-2inPoland[0][1]",
        "US+1inPoland[1][1]",
    ]
    pvs._sync_ussr_from_gamelog_lines("http://fake", jp_lines_ops_first, _fake_req("/summary"))
    assert committed_countries == [33, 33]


def test_olympic_die_modal_replays_while_waiting_for_die(monkeypatch):
    """When shadow is waiting on OLYMPIC_GAMES die roll after USSR SelectCard #20,
    _sync_ussr_from_gamelog_lines must commit the exact modal die pair (e.g. 2 vs 2)."""
    import scripts.play_vs_steam_ai as pvs

    die_commits: list[tuple[int, int]] = []
    waiting = {"val": {"kind": "OLYMPIC_GAMES", "needs_two_dice": True}}

    def _fake_req(url, body=None, method="POST"):
        if url.endswith("/summary"):
            return {
                "phase": "HEADLINE",
                "turn": 1,
                "ar": 0,
                "decision_player": "USSR" if waiting["val"] else "US",
                "decision_type": "ROLL_DIE" if waiting["val"] else "SELECT_CARD",
                "resolving_card_id": 20,
                "pending_op_card_id": 0,
                "us_hand": [],
                "active_effects": [],
                "defcon": 5,
                "vp": 0,
                "waiting_for_die": waiting["val"],
                "is_terminal": False,
            }
        if url.endswith("/commit_die_roll"):
            die_commits.append((int(body["roller_die"]), int(body["opp_die"])))
            waiting["val"] = None
            return {"record": {"action_name": "Roll OLYMPIC_GAMES: 2 vs 2", "vp": 0, "defcon": 5}}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req)
    ok = pvs._sync_ussr_from_gamelog_lines(
        "http://fake",
        ["Olympic Games", "Tie"],
        _fake_req("/summary"),
        modal_card_id=20,
        modal_die=2,
        modal_opp_die=2,
    )
    assert ok is True
    assert die_commits == [(2, 2)]


def test_align_live_board_in_place_updates_and_rejects_mass_diff(monkeypatch):
    """_align_live_board_in_place syncs valid diffs (and ignores stale exact-turn protection when
    protect_exact=False after USSR event fallback) while rejecting suspicious mass diffs."""
    import scripts.play_vs_steam_ai as pvs

    dummy_frame = np.zeros((1280, 2048, 3), dtype=np.uint8)
    synced_payloads: list[dict] = []

    monkeypatch.setattr(pvs, "_capture_raw", lambda _u: dummy_frame)
    monkeypatch.setattr(pvs, "has_center_card_preview", lambda _f: False)
    monkeypatch.setattr(pvs, "has_modal_confirm_circle", lambda _f: False)
    monkeypatch.setattr(pvs, "_has_colored_continue_btn", lambda _f: False)
    monkeypatch.setattr(pvs, "_sync_active_effect_icons", lambda *a, **kw: set())
    monkeypatch.setattr(pvs, "read_china_card_and_hand_counts", lambda _p, _f: {"china_card_holder": "US", "china_card_playable": True})
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    def _fake_req(url, body=None, method="POST"):
        if url.endswith("/sync_board_countries"):
            synced_payloads.append(body)
            return {"ok": True, "changed_countries": 2}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req)

    base_board = {str(i): [2, 0] for i in range(1, 16)}  # 15 populated countries
    shadow = {"turn": 5, "ar": 4, "countries": base_board}

    # Case 1: 2 countries changed (Iran removed by Muslim Revolution) with protect_exact=False -> syncs!
    live_good = {i: (2, 0) for i in range(1, 16)}
    live_good[1] = (0, 0)
    live_good[2] = (0, 0)
    monkeypatch.setattr(pvs, "read_board_countries_from_frame", lambda *a, **kw: dict(live_good))
    ok, f_out, _ = pvs._align_live_board_in_place(
        "http://hud",
        "http://eng",
        None,
        {},
        shadow,
        {},
        set(),
        label="Post-USSR-Event T5 AR4",
        gamelog_exact_turn=5,
        gamelog_exact_countries={1: (2, 0)},
        protect_exact=False,
    )
    assert ok is True
    assert f_out is dummy_frame
    assert synced_payloads[-1]["countries"]["1"] == [0, 0]

    # Case 2: Popup occludes map (15 -> 4 populated) -> rejected!
    live_occluded = {i: ((2, 0) if i <= 4 else (0, 0)) for i in range(1, 16)}
    monkeypatch.setattr(pvs, "read_board_countries_from_frame", lambda *a, **kw: dict(live_occluded))
    ok2, f_out2, _ = pvs._align_live_board_in_place(
        "http://hud", "http://eng", None, {}, shadow, {}, set(), label="Pre-T6 Headline", protect_exact=False
    )
    assert ok2 is False
    assert f_out2 is None


def test_find_open_gamelog_popup_spans_detects_scrolled_dense_text_popup():
    """A scrolled CIA Created* / Camp David Game Log popup with ~42% white text strokes in the
    bottom strip (y=0.945..0.990) must still be detected by find_open_gamelog_popup_spans, while
    a dark-navy hand tray (B - R >> 6) must still be rejected."""
    from alpha_struggle.steam_bridge.playdek_ui import find_open_gamelog_popup_spans

    # Bright ocean background
    frame = np.full((1280, 2048, 3), (170, 150, 120), dtype=np.uint8)
    # Dark-navy hand tray on left-center (must NOT be detected!)
    frame[int(0.75 * 1280) : 1280, int(0.25 * 2048) : int(0.45 * 2048)] = (95, 55, 40)
    # Charcoal Game Log popup at x=[0.70..0.89], y=[0.70..0.995]
    x0, x1 = int(0.70 * 2048), int(0.89 * 2048)
    frame[int(0.70 * 1280) : int(0.995 * 1280), x0:x1] = (45, 45, 45)
    # Pack ~42% bright beige/white text rows across y=0.945..0.990 (dropping m_bot to ~0.58)
    for row in range(int(0.945 * 1280), int(0.990 * 1280)):
        if row % 5 in (0, 1):
            frame[row, x0 + 10 : x1 - 10] = (210, 215, 220)

    spans = find_open_gamelog_popup_spans(frame)
    assert len(spans) == 1
    assert 0.68 <= spans[0][0] <= 0.71
    assert 0.88 <= spans[0][1] <= 0.90


def test_gamelog_stayed_dark_fallback_clicks_top_header_before_bottom_tab(monkeypatch):
    """When a scrolled Game Log popup stays dark after _ensure_gamelog_popups_closed, the brightness
    fallback must click the TOP close header bar (y=0.712, safely right of the floating card dock)
    instead of clicking the bottom tab (y=0.972, which sits inside the scrolled body)."""
    import scripts.play_vs_steam_ai as pvs

    clicks: list[tuple[float, float, str]] = []
    bright_f = np.full((1280, 2048, 3), (150, 145, 140), dtype=np.uint8)
    dark_f = np.full((1280, 2048, 3), (45, 45, 45), dtype=np.uint8)
    state = {"closed": False}

    def _fake_capture(_url):
        return bright_f if state["closed"] else dark_f

    def _fake_req(url, body=None, method="POST"):
        if isinstance(body, dict) and "nx" in body:
            nx, ny, lbl = float(body["nx"]), float(body["ny"]), str(body.get("label", ""))
            clicks.append((nx, ny, lbl))
            if abs(ny - 0.712) < 0.01:
                state["closed"] = True
        return {"ok": True}

    monkeypatch.setattr(pvs, "_capture_raw", _fake_capture)
    monkeypatch.setattr(pvs, "_req", _fake_req)
    monkeypatch.setattr(pvs, "_drag_norm", lambda *a, **kw: False)
    monkeypatch.setattr(pvs, "_ensure_gamelog_popups_closed", lambda *_a, **kw: kw.get("initial_frame"))
    monkeypatch.setattr(pvs, "_find_opened_gamelog_popup_xspan", lambda _f, _tx: (0.70, 0.89))
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    def _fake_ocr(_p, _f, roi):
        if roi[1] >= 0.90:
            return [("Turn3,Headline", 0.95, (0.792, 0.956))]
        return [
            ("USSRHeadlinesFormosan", 0.95, (0.79, 0.74)),
            ("USHeadlinesCIACreated*", 0.95, (0.79, 0.78)),
        ]

    monkeypatch.setattr(pvs, "ocr_roi", _fake_ocr)
    lines = pvs._read_latest_ussr_gamelog("http://fake", None, bright_f, turn=3, ar=0)
    assert lines is not None
    close_clicks = [c for c in clicks if "Close" in c[2] or "Toggle" in c[2]]
    assert len(close_clicks) == 1
    assert abs(close_clicks[0][1] - 0.712) < 0.005  # Clicked TOP header bar, NOT y=0.972!
    assert close_clicks[0][0] >= 0.795  # Avoided floating card dock [0.70..0.785]!


def test_parse_trap_escape_outcome_trusts_banner_text_over_false_pip():
    """Explicit Quagmire/Bear Trap result text ('Cancelled'/'Escaped' vs 'Failed'/'Remains')
    must override false Coup-ROI OpenCV pip counts (e.g. pip_die=5 on an escaped banner)."""
    import scripts.play_vs_steam_ai as pvs

    assert pvs._parse_trap_escape_outcome(["Quagmire*", "Quagmire is no longer in play."], pip_die=5) == 2
    assert pvs._parse_trap_escape_outcome(["Quagmire*", "Trap Broken! Escaped"], pip_die=6) == 2
    assert pvs._parse_trap_escape_outcome(["Quagmire*", "Failed! Remains trapped"], pip_die=2) == 5
    assert pvs._parse_trap_escape_outcome(["Die Roll: 3"], pip_die=5) == 3
    assert pvs._parse_trap_escape_outcome(["Banner"], pip_die=4) == 4


def test_align_shadow_missile_envy_headline_reads_2line_ussr_hl_and_stolen_card(monkeypatch):
    """T6 Headline regression: US headlined #49 Missile Envy, USSR headlined #62 "Lone Gunman"*
    (split across 2 lines in top-right slot), and floating card is stolen #50 "We Will Bury You".
    Must commit USSR Headline #62 (never older bottom-left #50) and stolen card #50 for rcid=49."""
    import scripts.play_vs_steam_ai as pvs

    dummy_frame = np.full((1280, 2048, 3), (120, 120, 120), dtype=np.uint8)
    commits: list[int] = []
    stage = {"s": "hl_ussr"}

    def _fake_req(url, body=None, method="POST"):
        if url.endswith("/summary"):
            if stage["s"] == "hl_ussr":
                return {
                    "phase": "HEADLINE",
                    "turn": 6,
                    "ar": 0,
                    "decision_player": "USSR",
                    "decision_type": "SELECT_CARD",
                    "resolving_card_id": 0,
                    "us_hand": [{"id": 57}],
                    "history": [{"side": "US", "action_name": "SelectCard #49 (Missile Envy)"}],
                    "waiting_for_die": None,
                    "is_terminal": False,
                }
            if stage["s"] == "me_steal":
                return {
                    "phase": "HEADLINE",
                    "turn": 6,
                    "ar": 0,
                    "decision_player": "USSR",
                    "decision_type": "SELECT_CARD",
                    "resolving_card_id": 49,
                    "us_hand": [{"id": 57}],
                    "waiting_for_die": None,
                    "is_terminal": False,
                }
            return {
                "phase": "HEADLINE",
                "turn": 6,
                "ar": 0,
                "decision_player": "US",
                "decision_type": "SELECT_OP_MODE",
                "resolving_card_id": 0,
                "pending_op_card_id": 50,
                "us_hand": [{"id": 57}],
                "waiting_for_die": None,
                "is_terminal": False,
            }
        if url.endswith("/ensure_card_in_hand"):
            return {"ok": True}
        if url.endswith("/legal_actions"):
            if stage["s"] == "hl_ussr":
                return {
                    "actions": [
                        {"flat_action_id": 50, "target_card_id": 50, "action_name": "SelectCard #50"},
                        {"flat_action_id": 62, "target_card_id": 62, "action_name": "SelectCard #62"},
                    ]
                }
            return {
                "actions": [
                    {"flat_action_id": 31, "target_card_id": 31, "action_name": "SelectCard #31"},
                    {"flat_action_id": 50, "target_card_id": 50, "action_name": "SelectCard #50"},
                ]
            }
        if url.endswith("/commit_action"):
            fid = int(body["flat_action_id"])
            commits.append(fid)
            if stage["s"] == "hl_ussr":
                stage["s"] = "me_steal"
            elif stage["s"] == "me_steal":
                stage["s"] = "us_ops"
            return {"record": {"action_name": f"SelectCard #{fid}", "vp": 12, "defcon": 3}}
        return {"ok": True}

    def _fake_ocr(_p, _f, roi):
        if roi[1] < 0.20:
            return [('"LONE', 0.95, [0.84, 0.05]), ('GUNMAN"*', 0.95, [0.84, 0.07])]
        # Bottom bar has an older Turn 5 tab on left mentioning We Will Bury You
        return [("We Will Bury You", 0.9, [0.20, 0.97]), ("Turn 6, Headline Phase", 0.95, [0.80, 0.96])]

    monkeypatch.setattr(pvs, "_req", _fake_req)
    monkeypatch.setattr(pvs, "ocr_roi", _fake_ocr)
    monkeypatch.setattr(pvs, "read_floating_event_card", lambda _p, _f: (50, "“We Will Bury You”"))
    monkeypatch.setattr(pvs, "has_center_card_preview", lambda _f: True)  # skip board scan
    monkeypatch.setattr(pvs, "has_modal_confirm_circle", lambda _f: False)
    monkeypatch.setattr(pvs, "_has_colored_continue_btn", lambda _f: False)

    ok = pvs._align_shadow_to_us_event("http://hud", "http://eng", None, dummy_frame, {}, {}, _fake_req("/summary"))
    assert ok is True
    assert commits == [62, 50]  # First USSR Headline #62 Lone Gunman, then Missile Envy stolen #50!


def test_find_gamelog_popup_top_y_handles_short_and_tall_popups():
    """Short 2-line Game Log popups (top at y=0.84) must return header y~0.854 instead of hardcoded 0.712."""
    import scripts.play_vs_steam_ai as pvs

    # Tall popup: y=[0.70..0.99]
    f_tall = np.full((1280, 2048, 3), (170, 150, 120), dtype=np.uint8)
    f_tall[int(0.70 * 1280) : int(0.99 * 1280), int(0.73 * 2048) : int(0.93 * 2048)] = (45, 45, 45)
    y_tall = pvs._find_gamelog_popup_top_y(f_tall, 0.73, 0.93)
    assert 0.705 <= y_tall <= 0.725

    # Short 2-line popup: y=[0.84..0.99]
    f_short = np.full((1280, 2048, 3), (170, 150, 120), dtype=np.uint8)
    f_short[int(0.84 * 1280) : int(0.99 * 1280), int(0.73 * 2048) : int(0.93 * 2048)] = (45, 45, 45)
    y_short = pvs._find_gamelog_popup_top_y(f_short, 0.73, 0.93)
    assert 0.845 <= y_short <= 0.865


def test_ussr_how_i_learned_choose_defcon_uses_live_defcon(monkeypatch):
    """When USSR plays #46 How I Learned to Stop Worrying* (CHOOSE_DEFCON) and Game Log omits
    an explicit DEFCON line, _sync_ussr_from_gamelog_lines must commit live_defcon (e.g. defcon_2)."""
    import scripts.play_vs_steam_ai as pvs

    committed: list[int] = []
    stage = {"dt": "CHOOSE_DEFCON"}

    def _fake_req(url, body=None, method="POST"):
        if url.endswith("/summary"):
            return {
                "phase": "ACTION_ROUND",
                "turn": 6,
                "ar": 6,
                "decision_player": "USSR" if stage["dt"] == "CHOOSE_DEFCON" else "US",
                "decision_type": stage["dt"],
                "resolving_card_id": 46,
                "pending_op_card_id": 0,
                "us_hand": [],
                "active_effects": [],
                "defcon": 2,
                "vp": 14,
                "waiting_for_die": None,
                "is_terminal": False,
            }
        if url.endswith("/legal_actions"):
            return {
                "actions": [
                    {"flat_action_id": 100 + d, "semantic_button": f"defcon_{d}", "action_name": f"Set DEFCON {d}"}
                    for d in (2, 3, 4, 5)
                ]
            }
        if url.endswith("/commit_action"):
            committed.append(int(body["flat_action_id"]))
            stage["dt"] = "SELECT_CARD"
            return {"record": {"action_name": f"Set DEFCON {body['flat_action_id'] - 100}", "vp": 14, "defcon": 2}}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req)
    ok = pvs._sync_ussr_from_gamelog_lines(
        "http://fake",
        ["Turn6,USSRAR6", "How I Learned ToStopWorrying*", "Event:HowILearnedToStop", "USSRMilitaryOpsto5"],
        _fake_req("/summary"),
        live_defcon=2,
    )
    assert ok is True
    assert committed == [102]  # defcon_2, never defcon_5!


def test_read_board_countries_rejects_plus10_leading_one_border_bleed(monkeypatch):
    """When existing_board has South Africa 3/0 and bottom-border bleed causes OCR to return 13/0,
    read_board_countries_from_frame must reject the impossible +10 jump and keep 3/0."""
    import scripts.import_steam_state as iss

    frame = np.full((1280, 2048, 3), (80, 80, 80), dtype=np.uint8)
    monkeypatch.setattr(iss, "detect_camera_dy", lambda _f: 0.0)
    monkeypatch.setattr(iss, "_detect_influence_tile", lambda _patch, side: (True, True) if side == "US" else (False, False))
    monkeypatch.setattr(iss, "_ocr_tile_digit", lambda _p, _patch, side, is_controlled=False: 13 if side == "US" else 0)

    board = iss.read_board_countries_from_frame(None, frame, {"63": [0.485, 0.758]}, existing_board={63: (3, 0)})
    assert board[63] == (3, 0)


def test_count_playdek_die_pips_rejects_yellow_map_and_reads_blue_red_dice():
    """count_playdek_die_pips must strictly filter red/blue die hue + rounded-square geometry so
    yellow Asia map tiles (India/Burma/Thailand behind a Quagmire banner) return None, while real
    US blue and USSR red dice return exact 1..6 pip counts."""
    from alpha_struggle.steam_bridge.playdek_ui import _scale_center_x, count_playdek_die_pips

    h, w = 1280, 2048
    rx0 = int(_scale_center_x(0.730, w, h) * w)
    rx1 = int(_scale_center_x(0.810, w, h) * w)
    y0, y1 = int(0.428 * h), int(0.530 * h)

    # 1. Yellow Asia landmass with 5 dark country-number holes -> MUST return None!
    f_yellow = np.full((h, w, 3), (40, 40, 40), dtype=np.uint8)
    f_yellow[y0 + 10 : y1 - 10, rx0 + 10 : rx1 - 10] = (30, 195, 220)  # bright yellow BGR
    for k in range(5):
        cv2.circle(f_yellow, (rx0 + 25 + k * 20, (y0 + y1) // 2), 6, (20, 20, 20), -1)
    assert count_playdek_die_pips(f_yellow) is None

    # 2. Real US blue square die with 4 white pips -> returns 4!
    f_blue = np.full((h, w, 3), (40, 40, 40), dtype=np.uint8)
    cx, cy = (rx0 + rx1) // 2, (y0 + y1) // 2
    cv2.rectangle(f_blue, (cx - 42, cy - 42), (cx + 42, cy + 42), (210, 110, 25), -1)  # solid blue BGR
    for dx, dy in ((-18, -18), (18, -18), (-18, 18), (18, 18)):
        cv2.circle(f_blue, (cx + dx, cy + dy), 7, (245, 245, 245), -1)
    assert count_playdek_die_pips(f_blue) == 4

    # 3. Real USSR red square die with 2 white pips -> returns 2!
    f_red = np.full((h, w, 3), (40, 40, 40), dtype=np.uint8)
    cv2.rectangle(f_red, (cx - 42, cy - 42), (cx + 42, cy + 42), (25, 35, 210), -1)  # solid red BGR
    for dx, dy in ((-18, -18), (18, 18)):
        cv2.circle(f_red, (cx + dx, cy + dy), 7, (245, 245, 245), -1)
    assert count_playdek_die_pips(f_red) == 2


def test_ocr_tile_digit_rechecks_fast_path_ge10_on_tighter_crop(monkeypatch):
    """When Fast-Path rec-only returns >=10 (e.g. '13' due to a 2x Retina left beige border bar),
    _ocr_tile_digit must NOT short-circuit; it must re-verify on the tighter horizontal crop."""
    import scripts.import_steam_state as iss

    # Synthetic 2x Retina blue controlled tile (36x38px) with white '3'-sized ink
    tile = np.full((36, 38, 3), (195, 110, 30), dtype=np.uint8)
    tile[6:30, 10:28] = (245, 245, 245)

    class _FakeOCR:
        def __call__(self, img, use_det=True, use_cls=False, use_rec=True):
            if not use_det:
                return ([("13", 0.92)], None)  # Fast path misreads border bar + '3' as '13'
            return ([([[0, 0], [10, 0], [10, 10], [0, 10]], "3", 0.99)], None)

    class _FakePerceptor:
        def _get_ocr(self):
            return _FakeOCR()

    assert iss._ocr_tile_digit(_FakePerceptor(), tile, "US", is_controlled=True) == 3


def test_import_live_steam_state_preserves_offscreen_edge_countries(monkeypatch):
    """Centered mid-game import_live_steam_state (full_scan=False) must preserve off-screen clipped
    edge countries (e.g. Argentina #82 0/2, Uruguay #83 0/2, Nordics) from existing shadow state
    instead of wiping them to 0/0 (which later tricks Puppet Governments into clicking them)."""
    import scripts.import_steam_state as iss

    dummy_frame = np.full((1280, 2048, 3), (80, 80, 80), dtype=np.uint8)
    imported_payloads: list[dict] = []

    def _fake_req(url, body=None, method="POST"):
        if url.endswith("/api/state"):
            return {"profile_path": None}
        if url.endswith("/summary"):
            return {
                "turn": 6,
                "ar": 0,
                "vp": 12,
                "defcon": 3,
                "us_space": 1,
                "ussr_space": 1,
                "us_milops": 0,
                "ussr_milops": 0,
                "countries": {
                    **{str(i): [2, 0] for i in range(1, 15)},
                    "82": [0, 2],  # Argentina (off-screen ny=0.808)
                    "83": [0, 2],  # Uruguay (off-screen ny=0.773)
                },
            }
        if url.endswith("/import_board_state"):
            imported_payloads.append(body)
            return {"legal_count": 8}
        return {"ok": True}

    class _FakePerceptor:
        def detect_hand_cards(self, _f, _roi):
            return []

        def ocr_roi(self, _f, _roi):
            return []

        def ocr_roi(self, _f, _roi):
            return []

    monkeypatch.setattr(iss, "ScreenPerceptor", _FakePerceptor)
    monkeypatch.setattr(iss.time, "sleep", lambda _s: None)
    monkeypatch.setattr(iss, "_req", _fake_req)
    monkeypatch.setattr(iss, "_capture_raw", lambda _u: dummy_frame)
    monkeypatch.setattr(iss, "detect_camera_dy", lambda _f: 0.0)
    monkeypatch.setattr(iss, "read_top_hud", lambda _p, _f: {"vp": 12, "defcon": 3, "turn": 6, "ar": 0, "active_side": "US", "is_headline": True})
    monkeypatch.setattr(iss, "ocr_roi", lambda _p, _f, _roi: [])
    monkeypatch.setattr(iss, "read_china_card_and_hand_counts", lambda _p, _f: {"china_card_holder": "US", "china_card_playable": True, "ussr_hand_count": 8})
    monkeypatch.setattr(iss, "read_space_and_milops", lambda _f: {"us_space": 1, "ussr_space": 1, "us_mil_ops": 0, "ussr_mil_ops": 0})
    # Centered scan returns ONLY visible countries 1..14 (omitting off-screen 82 Argentina & 83 Uruguay!)
    monkeypatch.setattr(iss, "read_board_countries_from_frame", lambda *a, **kw: {i: (2, 0) for i in range(1, 15)})

    iss.import_live_steam_state("http://hud", "http://eng", full_scan=False)
    assert imported_payloads
    sent_countries = imported_payloads[-1]["countries"]
    assert sent_countries["82"] == [0, 2]
    assert sent_countries["83"] == [0, 2]


def test_read_single_country_tile_detects_occupied_vs_empty(monkeypatch):
    """read_single_country_tile detects occupied USSR tile (e.g. Argentina 0/2) vs empty (0/0)
    so Puppet Governments' pre-click guard blocks illegal occupied targets."""
    import scripts.import_steam_state as iss

    frame = np.full((1280, 2048, 3), (120, 140, 90), dtype=np.uint8)
    # Empty country -> (0, 0)
    assert iss.read_single_country_tile(None, frame, 0.225, 0.729, 82) == (0, 0)

    # Paint realistic red USSR controlled tile (red box + bright white '2' glyph) on right half
    px, py = int(round(0.225 * 2048)), int(round(0.729 * 1280))
    frame[py - 6 : py + 30, px : px + 38] = (25, 30, 210)
    frame[py + 2 : py + 22, px + 11 : px + 26] = (245, 245, 245)
    monkeypatch.setattr(iss, "_ocr_tile_digit", lambda _p, _patch, side, is_controlled=False: 2 if side == "USSR" else 0)
    assert iss.read_single_country_tile(None, frame, 0.225, 0.729, 82) == (0, 2)


def test_subtitle_only_ussr_gamelog_defaults_to_safe_influence_not_event(monkeypatch):
    """When _read_latest_ussr_gamelog falls back to a 2-line bottom tab subtitle (e.g. ['Turn7,USSRAR3', 'ArmsRace'])
    with no Event:/Ops body, non-scoring cards must default to OPS_INFLUENCE rather than triggering a phantom Event."""
    import scripts.play_vs_steam_ai as pvs

    chosen_modes: list[str] = []
    stage = {"dt": "SELECT_CARD"}

    def _fake_req(url, body=None, method="POST"):
        if url.endswith("/summary"):
            return {
                "phase": "ACTION_ROUND",
                "turn": 7,
                "ar": 3,
                "decision_player": "USSR" if stage["dt"] != "DONE" else "US",
                "decision_type": stage["dt"],
                "resolving_card_id": 0,
                "pending_op_card_id": 39 if stage["dt"] != "SELECT_CARD" else 0,
                "us_hand": [],
                "active_effects": [],
                "defcon": 2,
                "vp": 14,
                "waiting_for_die": None,
                "is_terminal": False,
            }
        if url.endswith("/ensure_card_in_hand"):
            return {"ok": True}
        if url.endswith("/legal_actions"):
            if stage["dt"] == "SELECT_CARD":
                return {"actions": [{"flat_action_id": 1, "target_card_id": 39, "action_name": "SelectCard #39"}]}
            return {
                "actions": [
                    {"flat_action_id": 10, "semantic_button": "play_mode_event", "action_name": "EVENT"},
                    {"flat_action_id": 11, "semantic_button": "play_mode_ops_influence", "action_name": "OPS_INFLUENCE"},
                ]
            }
        if url.endswith("/commit_action"):
            fid = int(body["flat_action_id"])
            if fid == 1:
                stage["dt"] = "SELECT_PLAY_MODE"
                return {"record": {"action_name": "SelectCard #39", "vp": 14, "defcon": 2}}
            chosen_modes.append("EVENT" if fid == 10 else "OPS_INFLUENCE")
            stage["dt"] = "DONE"
            return {"record": {"action_name": chosen_modes[-1], "vp": 14, "defcon": 2}}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req)
    pvs._sync_ussr_from_gamelog_lines("http://fake", ["Turn7,USSRAR3", "ArmsRace"], _fake_req("/summary"))
    assert chosen_modes == ["OPS_INFLUENCE"]


def test_read_latest_ussr_gamelog_rejects_inprogress_bodyless_ar_tab(monkeypatch):
    """An in-progress AR tab with only map bleed + header + card name (e.g. ['Austral', 'Turn3,USSRAR4',
    'Indo-Pakistani War'] before war_result pops) must return None instead of prematurely guessing."""
    import scripts.play_vs_steam_ai as pvs

    frame = np.full((1280, 2048, 3), (120, 120, 120), dtype=np.uint8)
    monkeypatch.setattr(pvs, "_capture_raw", lambda _u: frame)
    monkeypatch.setattr(pvs, "_req", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(pvs, "_ensure_gamelog_popups_closed", lambda *_a, **_kw: frame)
    monkeypatch.setattr(pvs, "_find_opened_gamelog_popup_xspan", lambda _f, _tx: (0.73, 0.93))
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    def _fake_ocr(_p, _f, roi):
        if roi[1] >= 0.90:
            return [("Turn3,USSRAR4", 0.95, (0.82, 0.956)), ("Indo-Pakistani War", 0.95, (0.82, 0.985))]
        return [
            ("Austral", 0.90, (0.76, 0.68)),
            ("Turn3,USSRAR4", 0.95, (0.82, 0.74)),
            ("Indo-Pakistani War", 0.95, (0.82, 0.78)),
        ]

    monkeypatch.setattr(pvs, "ocr_roi", _fake_ocr)
    assert pvs._read_latest_ussr_gamelog("http://fake", None, frame, turn=3, ar=4) is None


def test_parse_trap_escape_outcome_ignores_bare_map_digits_and_rule_text():
    """Quagmire/Bear Trap escape parsing must strip instructional/DEFCON rule lines ('1-4 to escape',
    'DEFCON status will remain at 2') and NEVER misread a bare map digit '5' as a failed escape."""
    import scripts.play_vs_steam_ai as pvs

    # Bare map noise containing digit '5' (when banner already transitioned to normal Continue) -> None (not 5!)
    assert pvs._parse_trap_escape_outcome(["France", "5", "U.K.", "E. Germany"], pip_die=None) is None
    # Instructional text + explicit escape outcome -> 2 (escaped)
    assert (
        pvs._parse_trap_escape_outcome(
            ["Roll 1-4 to escape. 5-6 Quagmire remains", "DEFCON status will remain at 2", "Quagmire Cancelled!"],
            pip_die=5,
        )
        == 2
    )
    # Explicit failure text -> 5 (still trapped)
    assert pvs._parse_trap_escape_outcome(["Quagmire Remains in Play", "Failed!"], pip_die=2) == 5
    # Prefixed roll text without banner keywords -> exact roll
    assert pvs._parse_trap_escape_outcome(["Roll: 3", "5"], pip_die=5) == 3
    # Pure OpenCV pip fallback when no outcome text -> pip_die
    assert pvs._parse_trap_escape_outcome(["Quagmire", "5"], pip_die=2) == 2


def test_is_phantom_us_event_during_ussr_modal_detects_independent_reds_and_headline_drift():
    """When shadow holds a phantom US event substep (e.g. #22 Independent Reds skipped by Playdek)
    while Steam already popped USSR's AR1 coup_result modal, drain the phantom step instead of dismissing."""
    import scripts.play_vs_steam_ai as pvs

    # Exact Batch 3 L442 regression: shadow in HEADLINE US rcid=22, Steam on AR1 USSR coup_result
    assert pvs._is_phantom_us_event_during_ussr_modal(
        {"decision_player": "US", "resolving_card_id": 22, "phase": "HEADLINE", "ar": 0},
        {"ar": 1, "active_side": "USSR"},
        "coup_result",
    ) is True
    # Action round #22 phantom during USSR turn
    assert pvs._is_phantom_us_event_during_ussr_modal(
        {"decision_player": "US", "resolving_card_id": 22, "phase": "ACTION_ROUND", "ar": 2},
        {"ar": 2, "active_side": "USSR"},
        "war_result",
    ) is True
    # Normal US AR (rcid=0) -> False
    assert pvs._is_phantom_us_event_during_ussr_modal(
        {"decision_player": "US", "resolving_card_id": 0, "phase": "ACTION_ROUND", "ar": 1},
        {"ar": 1, "active_side": "US"},
        "coup_result",
    ) is False
    # Non-action info modal ('view_hand') -> False
    assert pvs._is_phantom_us_event_during_ussr_modal(
        {"decision_player": "US", "resolving_card_id": 22, "phase": "HEADLINE", "ar": 0},
        {"ar": 1, "active_side": "USSR"},
        "view_hand",
    ) is False


def test_sync_live_hud_scalars_skips_eot_defcon_bounce_and_phantom_us_event(monkeypatch):
    """_sync_live_hud_scalars must NOT bounce DEFCON 3->2 during End-of-Turn -> Headline transition
    and must NOT drop DEFCON 4->3 while shadow holds phantom US rcid=22 during USSR's AR1 Coup."""
    import scripts.play_vs_steam_ai as pvs

    calls: list[dict] = []

    def _fake_req(url, body=None, method="POST"):
        if url.endswith("/sync_scalars"):
            calls.append(dict(body))
            return {"changed": body}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req)
    pvs._PENDING_DEFCON_JUMP = None
    pvs._PENDING_VP_JUMP = None
    pvs._PENDING_VP_JUMP_COUNT = 0

    # 1. End-of-turn transition: shadow already in HEADLINE (DEFCON=3) while Steam HUD still shows AR6 / EOT DEFCON=2
    pvs._sync_live_hud_scalars(
        "http://fake",
        {"defcon": 2, "ar": 6, "is_end_of_turn": True},
        {"decision_player": "US", "waiting_for_die": None, "phase": "HEADLINE", "defcon": 3, "vp": 0, "resolving_card_id": 0},
    )
    assert calls == [], f"Should skip EOT DEFCON bounce, got {calls}"

    # 2. Phantom US event rcid=22 during USSR AR1 Coup: do NOT drop DEFCON 4->3 before replaying Thailand Coup!
    pvs._sync_live_hud_scalars(
        "http://fake",
        {"defcon": 3, "ar": 1, "active_side": "USSR"},
        {"decision_player": "US", "waiting_for_die": None, "phase": "HEADLINE", "defcon": 4, "vp": 2, "resolving_card_id": 22},
    )
    assert calls == [], f"Should skip DEFCON drop during phantom rcid=22, got {calls}"

    # 3. Normal US AR1: DEFCON sync works as expected
    pvs._sync_live_hud_scalars(
        "http://fake",
        {"defcon": 3, "ar": 1, "active_side": "US"},
        {"decision_player": "US", "waiting_for_die": None, "phase": "ACTION_ROUND", "defcon": 4, "vp": 2, "resolving_card_id": 0},
    )
    assert calls == [{"defcon": 3}]


def test_read_latest_ussr_gamelog_pass2_matches_garbled_ssrar_at_far_right(monkeypatch):
    """Exact Batch 1 L294 regression: 'Turn2,SSRAR' (missing leading 'U' and trailing '6') at the far-right
    edge of the Game Log bar must match via Pass 2 once the bar stops moving."""
    import scripts.play_vs_steam_ai as pvs

    frame = np.full((1280, 2048, 3), (120, 120, 120), dtype=np.uint8)
    monkeypatch.setattr(pvs, "_capture_raw", lambda _u: frame)
    monkeypatch.setattr(pvs, "_req", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(pvs, "_drag_norm", lambda *_a, **_kw: True)
    monkeypatch.setattr(pvs, "_ensure_gamelog_popups_closed", lambda *_a, **_kw: frame)
    monkeypatch.setattr(pvs, "_find_opened_gamelog_popup_xspan", lambda _f, _tx: (0.50, 0.72))
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    def _fake_ocr(_p, _f, roi):
        if roi[1] >= 0.90:
            return [
                ("Turn 2,USSRAR5", 0.95, (0.216, 0.956)),
                ("Turn 2,USAR5", 0.95, (0.405, 0.956)),
                ("Turn2,SSRAR", 0.92, (0.609, 0.956)),
                ("Fidel*", 0.95, (0.609, 0.985)),
                ("Turn2,USAR6", 0.95, (0.799, 0.956)),
            ]
        return [
            ("Turn2,USSRAR6", 0.95, (0.60, 0.74)),
            ("Fidel*", 0.95, (0.60, 0.78)),
            ("Event:Fidel*", 0.95, (0.60, 0.82)),
            ("USSR +3 in Cuba [0][3]", 0.95, (0.60, 0.86)),
        ]

    # Mark popup pixels dark so _read_popup_page accepts them
    popup_frame = frame.copy()
    popup_frame[int(0.70 * 1280) : int(0.95 * 1280), int(0.50 * 2048) : int(0.72 * 2048)] = (30, 30, 30)
    calls_cap = {"n": 0}

    def _cap(_u):
        calls_cap["n"] += 1
        # After clicking the tab (attempt 1 clicks tab after 1 drag), return dark popup frame
        return popup_frame if calls_cap["n"] >= 2 else frame

    monkeypatch.setattr(pvs, "_capture_raw", _cap)
    monkeypatch.setattr(pvs, "ocr_roi", _fake_ocr)
    res = pvs._read_latest_ussr_gamelog("http://fake", None, frame, turn=2, ar=6)
    assert res is not None and any("Fidel" in ln for ln in res)


def test_detect_camera_dy_rejects_turn_banner_and_tracks_thin_europe_ribbon():
    """detect_camera_dy must reject thick Turn Banner / Coup-restriction overlays filling the lower strip
    (preventing bogus dy=+0.108/+0.114 shifts that miss Vietnam by 138px!) while tracking thin shifted ribbons."""
    from alpha_struggle.steam_bridge.playdek_ui import detect_camera_dy

    h, w = 1280, 2048
    # Base pale ocean map
    base = np.full((h, w, 3), (155, 142, 120), dtype=np.uint8)
    # 1. Centered thin Europe flag ribbon (~24px tall around y=0.220)
    f_center = base.copy()
    f_center[int(0.211 * h) : int(0.229 * h), int(0.28 * w) : int(0.36 * w)] = (210, 80, 30)
    assert detect_camera_dy(f_center) == 0.0

    # 2. Genuinely panned Nordics (+0.085) and South (-0.075)
    f_north = np.roll(f_center, int(0.085 * h), axis=0)
    f_south = np.roll(f_center, int(-0.075 * h), axis=0)
    assert abs(detect_camera_dy(f_north) - 0.085) < 0.01
    assert abs(detect_camera_dy(f_south) + 0.075) < 0.01

    # 3. Solid blue Turn Banner covering y=0.30..0.52 (exact stuck_now.png / Coup overlay failure mode) -> MUST return 0.0!
    f_banner = f_center.copy()
    f_banner[int(0.30 * h) : int(0.52 * h), :] = (180, 110, 45)
    assert detect_camera_dy(f_banner) == 0.0


def test_detect_hand_cards_slot_first_resolves_nixon_vs_china_card(monkeypatch):
    """A 2-line suffix ('THE CHINA CARD*') inside 3-line 'NIXON PLAYS THE CHINA CARD*' must NOT
    overwrite the real 'THE CHINA CARD' in another slot or displace Nixon Plays the China Card."""
    from alpha_struggle.steam_bridge.perception import OCRBox, ScreenPerceptor
    from scripts.auto_play_steam import _dedup_cards

    p = ScreenPerceptor()
    fake_boxes = [
        # Slot 1 (x=0.293): The China Card (slightly lower OCR confidence)
        OCRBox(text="THE CHINA", score=0.9509, bbox_norm=[0.271, 0.827, 0.315, 0.841], center_norm=[0.293, 0.834]),
        OCRBox(text="CARD", score=0.9944, bbox_norm=[0.282, 0.841, 0.306, 0.856], center_norm=[0.294, 0.848]),
        # Slot 4 (x=0.500): Nixon Plays the China Card (higher OCR confidence on suffix!)
        OCRBox(text="NIXONPLAYS", score=0.9916, bbox_norm=[0.476, 0.827, 0.525, 0.840], center_norm=[0.500, 0.833]),
        OCRBox(text="THE CHINA", score=0.9661, bbox_norm=[0.479, 0.840, 0.520, 0.852], center_norm=[0.500, 0.846]),
        OCRBox(text="CARD*", score=0.9903, bbox_norm=[0.488, 0.853, 0.513, 0.868], center_norm=[0.500, 0.861]),
        # Slot 6 (x=0.638): Cultural Revolution (must not emit spurious Muslim Revolution)
        OCRBox(text="CULTURAL", score=0.9955, bbox_norm=[0.616, 0.828, 0.659, 0.840], center_norm=[0.638, 0.834]),
        OCRBox(text="REVOLUTION*", score=0.9915, bbox_norm=[0.609, 0.841, 0.666, 0.858], center_norm=[0.638, 0.849]),
    ]
    monkeypatch.setattr(p, "ocr_roi", lambda frame, roi: list(fake_boxes))
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    cards = p.detect_hand_cards(frame, [0.06, 0.81, 0.94, 0.95])
    ids = [c.card_id for c in cards]
    assert ids == [6, 71, 58], f"Expected [China Card=6, Nixon=71, Cultural Rev=58], got {[(c.card_id, c.name) for c in cards]}"
    assert abs(cards[0].click_norm[0] - 0.293) < 0.01
    assert abs(cards[1].click_norm[0] - 0.500) < 0.01

    # Also verify _dedup_cards breaks ties in favor of longer OCR text
    tied = [
        {"card_id": 6, "name": "The China Card", "match_score": 0.9915, "ocr_text": "THE CHINA CARD*", "click_norm": [0.4997, 0.91]},
        {"card_id": 71, "name": "Nixon Plays the China Card", "match_score": 0.9915, "ocr_text": "NIXONPLAYS THE CHINA CARD*", "click_norm": [0.5003, 0.91]},
    ]
    deduped = _dedup_cards(tied)
    assert [c["card_id"] for c in deduped] == [71]


def test_ussr_coup_gamelog_prefers_explicit_target_over_cmc_cuba_removal(monkeypatch):
    """When USSR cancels Cuban Missile Crisis (`USSR -2 in Cuba`) right before couping Haiti
    (`Target: Haiti`), `_sync_ussr_from_gamelog_lines` MUST commit Haiti (#72) — NEVER Cuba (#71)
    which would cause a phantom DEFCON-1 game over at DEFCON 2!"""
    import scripts.play_vs_steam_ai as pvs

    committed: list[int] = []
    stage = {"step": 0}

    def fake_req(url: str, body=None, method: str = "POST"):
        if url.endswith("/summary"):
            if stage["step"] == 0:
                return {"decision_player": "USSR", "decision_type": "SELECT_CARD", "phase": "ACTION_ROUND", "turn": 7, "ar": 2, "defcon": 2}
            if stage["step"] == 1:
                return {"decision_player": "USSR", "decision_type": "SELECT_PLAY_MODE", "phase": "ACTION_ROUND", "turn": 7, "ar": 2, "defcon": 2}
            if stage["step"] == 2:
                return {"decision_player": "USSR", "decision_type": "POINT_NODE", "phase": "ACTION_ROUND", "turn": 7, "ar": 2, "defcon": 2}
            return {"decision_player": "NONE", "decision_type": "ROLL_DIE", "phase": "ACTION_ROUND", "turn": 7, "ar": 2, "defcon": 2, "waiting_for_die": {"roll_type": "COUP"}}
        if url.endswith("/ensure_card_in_hand"):
            return {"ok": True}
        if url.endswith("/legal_actions"):
            if stage["step"] == 0:
                return {"actions": [{"flat_action_id": 48, "ui_intent": "select_card", "target_card_id": 49}]}
            if stage["step"] == 1:
                return {"actions": [{"flat_action_id": 113, "ui_intent": "play_mode", "semantic_button": "play_mode_ops_coup"}]}
            return {
                "actions": [
                    {"flat_action_id": 187, "ui_intent": "country", "target_country_id": 71},
                    {"flat_action_id": 188, "ui_intent": "country", "target_country_id": 72},
                ]
            }
        if url.endswith("/commit_action"):
            committed.append(int(body["flat_action_id"]))
            stage["step"] += 1
            return {"record": {"action_name": f"act_{body['flat_action_id']}", "vp": 12, "defcon": 2}}
        if url.endswith("/commit_die_roll"):
            return {"record": {"action_name": "Roll COUP: 1", "vp": 12, "defcon": 2}}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", fake_req)
    lines = [
        "Turn7,USSRAR2",
        "MissileEnvy",
        "Coup(2Ops):",
        "USSR-2inCuba[5][1]",
        "CubanMissileCrisis*isno",
        "longerinplay.",
        "Target:Haiti",
        "SUCCESS:1[+2-2x1=1]",
        "US-1inHaiti[2][0]",
        "USSRMilitaryOpsto2",
    ]
    pvs._sync_ussr_from_gamelog_lines("http://127.0.0.1:8771", lines, {"phase": "ACTION_ROUND", "turn": 7, "ar": 2, "defcon": 2}, live_defcon=2)
    assert 188 in committed, f"Expected Haiti (188) to be committed, got {committed}"
    assert 187 not in committed, f"Cuba (187) must NOT be couped from CMC removal line! got {committed}"


def test_select_default_layout_profile_aspect_ratio(monkeypatch, tmp_path):
    """Windows auto-selects 16:9 layout for widescreen windows (1600x900 / 1920x1080) and 4:3 layout for 1024x768."""
    from alpha_struggle.steam_bridge import window_io

    cfg = tmp_path / "configs"
    cfg.mkdir()
    (cfg / "steam_layout_win.json").write_text("{}", encoding="utf-8")
    (cfg / "steam_layout_win_16_9.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(window_io.platform, "system", lambda: "Windows")

    r_16_9 = window_io.WindowRect(x=0, y=0, width=1600, height=900)
    r_4_3 = window_io.WindowRect(x=0, y=0, width=1024, height=768)
    assert window_io.select_default_layout_profile(tmp_path, r_16_9).name == "steam_layout_win_16_9.json"
    assert window_io.select_default_layout_profile(tmp_path, r_4_3).name == "steam_layout_win.json"


def test_ussr_driver_us_gamelog_tab_matching_and_us_setup_reader():
    """Verify USSR driver strictly matches blue `US AR` tabs (never `USSR AR`) and parses US Headline."""
    from scripts.play_ussr_vs_steam_ai import _extract_us_headline_card, _match_us_gamelog_tab

    assert _match_us_gamelog_tab("Turn 1, US AR1", 1, 1)
    assert _match_us_gamelog_tab("Turn 4, US AR3", 4, 3)
    assert not _match_us_gamelog_tab("Turn 1, USSR AR1", 1, 1)
    assert not _match_us_gamelog_tab("Turn 1, SSR AR1", 1, 1)
    assert not _match_us_gamelog_tab("Turn 2, US AR1", 1, 1)
    assert _match_us_gamelog_tab("Turn 3, Headline Phase", 3, 0)

    hl_lines = [
        "VietnamRevolts*&MarshallPlan*",
        "USSRHeadlinesVietnam",
        "Revolts*",
        "USHeadlinesMarshallPlan*",
        "Event:MarshallPlan*",
    ]
    assert _extract_us_headline_card(hl_lines, excluded_ids={9}) == 23


def test_read_china_card_ussr_faceup_vs_facedown():
    """Verify read_china_card_and_hand_counts distinguishes USSR China Card FACE-UP vs FACE-DOWN."""
    from scripts.import_steam_state import read_china_card_and_hand_counts

    class _DummyPerceptor:
        def ocr_roi(self, _img, _roi):
            return []

    # Base dark top bar (no US red China Card icon on top-left)
    base = np.full((900, 1600, 3), (30, 30, 30), dtype=np.uint8)
    # Bright red USSR China Card icon on top-right [0.870..0.902, 0.030..0.066] -> FACE-UP
    up = base.copy()
    up[int(0.032 * 900) : int(0.064 * 900), int(0.875 * 1600) : int(0.900 * 1600)] = (15, 20, 210)
    res_up = read_china_card_and_hand_counts(_DummyPerceptor(), up)
    assert res_up["china_card_holder"] == "USSR"
    assert res_up["china_card_playable"] is True

    # Dimmed dark maroon USSR China Card icon -> FACE-DOWN
    down = base.copy()
    down[int(0.032 * 900) : int(0.064 * 900), int(0.875 * 1600) : int(0.900 * 1600)] = (10, 10, 65)
    res_down = read_china_card_and_hand_counts(_DummyPerceptor(), down)
    assert res_down["china_card_holder"] == "USSR"
    assert res_down["china_card_playable"] is False


def test_ussr_ui_crimson_modal_tray_tabs_and_war_die():
    """Verify USSR crimson UI detection: right-edge gold/red circle, crimson hand tray rejection, red tabs, War die."""
    import cv2
    from alpha_struggle.steam_bridge.playdek_ui import (
        count_playdek_die_pips,
        find_open_gamelog_popup_spans,
        has_modal_confirm_circle,
        is_player_hand_tab_active,
    )

    # 1. Bare 16:9 map with dimmed ocean + red China patch near narrow_x=0.766 MUST NOT trigger modal confirm circle
    bare = np.full((900, 1600, 3), (80, 80, 80), dtype=np.uint8)
    bare[int(0.36 * 900) : int(0.48 * 900), int(0.73 * 1600) : int(0.80 * 1600)] = (20, 30, 180)
    assert has_modal_confirm_circle(bare) is False

    # 2. Glowing crimson/gold USSR confirm circle on the right edge (0.964, 0.420) MUST trigger,
    #    while horizontal red Play Mode menu bars spanning [0.78..1.00, 0.30..0.54] MUST NOT trigger!
    modal = bare.copy()
    cv2.circle(modal, (int(0.964 * 1600), int(0.420 * 900)), 34, (30, 50, 210), -1)
    cv2.circle(modal, (int(0.964 * 1600), int(0.420 * 900)), 18, (80, 210, 250), -1)
    assert has_modal_confirm_circle(modal) is True

    red_menu = bare.copy()
    red_menu[int(0.30 * 900) : int(0.54 * 900), int(0.78 * 1600) : 1600] = (25, 35, 165)
    assert has_modal_confirm_circle(red_menu) is False

    # 3. USSR pure-crimson empty hand tray BGR=(0,0,40) MUST NOT false-trigger open Game Log popup spans
    ussr_tray = np.full((900, 1600, 3), (120, 115, 110), dtype=np.uint8)
    ussr_tray[int(0.76 * 900) : int(0.93 * 900), :] = (0, 0, 40)
    ussr_tray[int(0.94 * 900) : int(0.995 * 900), :] = (45, 45, 45)
    assert find_open_gamelog_popup_spans(ussr_tray) == []

    # 4. USSR active red hand tabs: bright crimson on PLAYER HAND -> True; bright crimson on DISCARD -> False
    tab_ok = ussr_tray.copy()
    tab_ok[int(0.782 * 900) : int(0.812 * 900), int(0.05 * 1600) : int(0.18 * 1600)] = (12, 37, 157)
    tab_ok[int(0.782 * 900) : int(0.812 * 900), int(0.21 * 1600) : int(0.34 * 1600)] = (8, 22, 76)
    tab_ok[int(0.782 * 900) : int(0.812 * 900), int(0.37 * 1600) : int(0.50 * 1600)] = (25, 38, 78)
    assert is_player_hand_tab_active(tab_ok) is True

    tab_disc = tab_ok.copy()
    tab_disc[int(0.782 * 900) : int(0.812 * 900), int(0.05 * 1600) : int(0.18 * 1600)] = (8, 22, 76)
    tab_disc[int(0.782 * 900) : int(0.812 * 900), int(0.21 * 1600) : int(0.34 * 1600)] = (12, 37, 157)
    assert is_player_hand_tab_active(tab_disc) is False

    # 5. Red War modal die at y=0.39..0.46 (x=0.682..0.722 in 16:9) reads exact pip count (3) with default ROI
    die_frame = np.full((900, 1600, 3), (70, 70, 70), dtype=np.uint8)
    x0, y0, x1, y1 = int(0.682 * 1600), int(0.390 * 900), int(0.722 * 1600), int(0.462 * 900)
    die_frame[y0:y1, x0:x1] = (15, 15, 220)
    for px, py in ((x0 + 16, y0 + 16), ((x0 + x1) // 2, (y0 + y1) // 2), (x1 - 16, y1 - 16)):
        cv2.circle(die_frame, (px, py), 6, (10, 10, 10), -1)
    assert count_playdek_die_pips(die_frame) == 3


def test_sync_live_hud_scalars_ussr_side_skips_us_opponent_and_syncs_ussr(monkeypatch):
    """In --side USSR mode, _sync_live_hud_scalars(my_side='USSR') must SKIP syncing during US AI's turn
    (so US Coup/Scoring VP & DEFCON are never double-counted) and SYNC during USSR's own turn."""
    import scripts.play_vs_steam_ai as pvs

    calls: list[dict] = []

    def _fake_req(url, body=None, method="POST"):
        if url.endswith("/sync_scalars"):
            calls.append(dict(body))
            return {"changed": body}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req)
    pvs._PENDING_DEFCON_JUMP = None
    pvs._PENDING_VP_JUMP = None
    pvs._PENDING_VP_JUMP_COUNT = 0

    # Opponent (US) turn in --side USSR -> MUST skip!
    pvs._sync_live_hud_scalars(
        "http://fake",
        {"vp": 4, "defcon": 3, "ar": 1, "active_side": "US"},
        {"decision_player": "US", "waiting_for_die": None, "phase": "ACTION_ROUND", "defcon": 4, "vp": 2, "resolving_card_id": 0},
        my_side="USSR",
    )
    assert calls == [], f"Should skip scalar sync during opponent US turn, got {calls}"

    # Own (USSR) turn in --side USSR -> MUST sync!
    pvs._sync_live_hud_scalars(
        "http://fake",
        {"vp": 4, "defcon": 3, "ar": 2, "active_side": "USSR"},
        {"decision_player": "USSR", "waiting_for_die": None, "phase": "ACTION_ROUND", "defcon": 4, "vp": 2, "resolving_card_id": 0},
        my_side="USSR",
    )
    assert calls == [{"vp": 4, "defcon": 3}]


def test_ussr_inspect_modal_war_result_trusts_explicit_victory_defeat_text(monkeypatch):
    """play_ussr_vs_steam_ai._inspect_modal must override missing/misread pips with explicit VICTORY (6)
    or DEFEAT (1) text on War Event modals."""
    import scripts.play_ussr_vs_steam_ai as pvu

    dummy = np.zeros((900, 1600, 3), dtype=np.uint8)
    monkeypatch.setattr(pvu, "count_playdek_die_pips", lambda *_a, **_kw: None)

    monkeypatch.setattr(
        pvu,
        "ocr_roi",
        lambda _p, _f, _roi: [
            ("KOREAN WAR", 0.99, [0.5, 0.20]),
            ("Result Summary", 0.99, [0.5, 0.30]),
            ("South Korea", 0.98, [0.5, 0.40]),
            ("DEFEAT!", 0.99, [0.5, 0.50]),
        ],
    )
    kind, _lines, cid, country_id, die1, _die2 = pvu._inspect_modal(object(), dummy, turn=2, roller_side="US")
    assert kind == "war_result" and cid == 11 and country_id == 44 and die1 == 1

    monkeypatch.setattr(
        pvu,
        "ocr_roi",
        lambda _p, _f, _roi: [
            ("INDO-PAKISTANI WAR", 0.99, [0.5, 0.20]),
            ("Result Summary", 0.99, [0.5, 0.30]),
            ("Pakistan", 0.98, [0.5, 0.40]),
            ("VICTORY!", 0.99, [0.5, 0.50]),
        ],
    )
    kind2, _lines2, cid2, country_id2, die1_2, _die2_2 = pvu._inspect_modal(object(), dummy, turn=2, roller_side="US")
    assert kind2 == "war_result" and cid2 == 24 and country_id2 == 32 and die1_2 == 6


def test_read_latest_us_gamelog_rejects_inprogress_bodyless_ar_tab(monkeypatch):
    """Exact T3 AR4 Socialist Governments regression: an in-progress body-less US AR tab
    (['SocialistGovernments'] before US AI finishes its 3 Ops) MUST return [] so USSR does not
    fire its 'Remove 3 Influence' clicks onto 'Waiting for opponent to decide'."""
    import scripts.play_ussr_vs_steam_ai as pvu

    frame = np.full((1280, 2048, 3), (120, 120, 120), dtype=np.uint8)
    monkeypatch.setattr(pvu, "_capture_raw", lambda _u: frame)
    monkeypatch.setattr(pvu, "_req", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(pvu, "_drag_norm", lambda *_a, **_kw: True)
    monkeypatch.setattr(pvu, "_ensure_gamelog_popups_closed", lambda *_a, **_kw: frame)
    monkeypatch.setattr(pvu, "_find_opened_gamelog_popup_xspan", lambda _f, _tx: (0.73, 0.92))
    monkeypatch.setattr(pvu, "_find_gamelog_popup_top_y", lambda *_a, **_kw: 0.72)
    monkeypatch.setattr(pvu.time, "sleep", lambda _s: None)

    def _fake_ocr(_p, _f, roi):
        if roi[1] >= 0.90:
            return [("Turn 3, US AR4", 0.95, [0.82, 0.96]), ("SocialistGovernments", 0.95, [0.82, 0.985])]
        return [("SocialistGovernments", 0.95, [0.82, 0.78])]

    monkeypatch.setattr(pvu, "ocr_roi", _fake_ocr)
    assert pvu._read_latest_us_gamelog("http://fake", object(), frame, turn=3, ar=4, retries=1) == []


def test_ussr_find_continue_banner_never_clicks_pass_or_return_it(monkeypatch):
    """Exact T4 Headline Junta regression: _find_continue_banner_xy must return None on colored 'Pass',
    'Return It', or 'Do Not Discard' buttons — ONLY clicking when OCR explicitly reads 'Continue'."""
    import scripts.play_ussr_vs_steam_ai as pvu

    dummy = np.zeros((1280, 2048, 3), dtype=np.uint8)
    monkeypatch.setattr(pvu, "_has_colored_continue_btn", lambda _f: True)

    for non_cont in ("Pass", "Return It", "Do Not Discard", "End Realignment"):
        monkeypatch.setattr(pvu, "ocr_roi", lambda _p, _f, _roi, lbl=non_cont: [(lbl, 0.99, [0.936, 0.727])])
        assert pvu._find_continue_banner_xy(object(), dummy) is None

    monkeypatch.setattr(pvu, "ocr_roi", lambda _p, _f, _roi: [("Continue", 0.99, [0.936, 0.727])])
    assert pvu._find_continue_banner_xy(object(), dummy) == [0.936, 0.727]


def test_ussr_detect_revealed_headline_pair_resolving_us_card_in_dock(monkeypatch):
    """Exact T1 Headline Olympic Games regression: Playdek places the currently resolving
    US Headline (#20 Olympic Games) in the lower-right floating dock and USSR's waiting
    Headline (#15 Nasser) at top-right. Must return (20, 15), NEVER inverted (15, 20)!"""
    import scripts.play_ussr_vs_steam_ai as pvu

    dummy = np.zeros((1280, 2048, 3), dtype=np.uint8)

    def _fake_ocr(_p, _f, roi):
        x0, y0, x1, y1 = roi
        if y0 >= 0.90:
            return [("Turn 1, Headline Phase", 0.95, [0.59, 0.96]), ("Nasser*&OlympicGames", 0.98, [0.60, 0.985])]
        if x0 < 0.20 and y0 < 0.10:
            return [("7", 0.88, [0.10, 0.05])]
        if x0 >= 0.70 and y0 < 0.10:
            return [("NASSER*", 0.99, [0.84, 0.05])]
        return [("OLYMPIC", 0.99, [0.74, 0.71]), ("GAMES", 0.99, [0.74, 0.72])]

    monkeypatch.setattr(pvu, "ocr_roi", _fake_ocr)
    assert pvu._detect_revealed_headline_pair(object(), dummy, turn=1, known_ussr_cid=15) == (20, 15)
    assert pvu._detect_revealed_headline_pair(object(), dummy, turn=1) == (20, 15)


def test_ussr_read_latest_us_gamelog_rejects_garbled_headline_popup(monkeypatch):
    """Exact T1 Headline Olympic Games regression: occluded Headline Game Log returning
    garbage OCR like ['3', 'I3'] MUST be rejected (return []) instead of poisoning Headline."""
    import scripts.play_ussr_vs_steam_ai as pvu

    frame = np.full((1280, 2048, 3), (120, 120, 120), dtype=np.uint8)
    monkeypatch.setattr(pvu, "_capture_raw", lambda _u: frame)
    monkeypatch.setattr(pvu, "_req", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(pvu, "_drag_norm", lambda *_a, **_kw: True)
    monkeypatch.setattr(pvu, "_ensure_gamelog_popups_closed", lambda *_a, **_kw: frame)
    monkeypatch.setattr(pvu, "_find_opened_gamelog_popup_xspan", lambda _f, _tx: (0.50, 0.69))
    monkeypatch.setattr(pvu, "_find_gamelog_popup_top_y", lambda *_a, **_kw: 0.72)
    monkeypatch.setattr(pvu.time, "sleep", lambda _s: None)

    def _fake_ocr(_p, _f, roi):
        if roi[1] >= 0.90:
            return [("Turn 1, Headline Phase", 0.95, [0.59, 0.96])]
        return [("3", 0.85, [0.55, 0.78]), ("I3", 0.85, [0.58, 0.81])]

    monkeypatch.setattr(pvu, "ocr_roi", _fake_ocr)
    assert pvu._read_latest_us_gamelog("http://fake", object(), frame, turn=1, ar=0, retries=1) == []


def test_ussr_sync_us_from_gamelog_refuses_random_fallback_when_unreadable(monkeypatch):
    """_sync_us_from_gamelog_lines must return False when card title is unreadable and
    allow_card_fallback=False, and must never pick a Scoring card when allow_card_fallback=True."""
    import scripts.play_ussr_vs_steam_ai as pvu

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 1,
            "ar": 0,
            "phase": "HEADLINE",
            "decision_player": "US",
            "vp": 0,
            "defcon": 5,
            "us_hand": [1, 2, 3, 20, 23, 25, 27, 29],
            "ussr_hand": [15, 8, 9, 10, 11, 13, 14, 17],
            "preserve_existing": False,
        }
    )

    def _fake_req(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(
                payload["side"], payload["card_id"], force_from_opp=bool(payload.get("force_from_opp", False))
            )
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(payload["flat_action_id"])}
        if url.endswith("/commit_die_roll"):
            return {"record": bridge.commit_die_roll(payload["roller_die"], payload.get("opp_die", 0))}
        if url.endswith("/sync_board_countries"):
            return {"ok": True}
        return {"ok": True}

    monkeypatch.setattr(pvu, "_req", _fake_req)
    monkeypatch.setattr(pvu, "_commit_legal", lambda u, pred, lbl: _fake_commit(bridge, pred))

    def _fake_commit(br, pred):
        for a in br.legal_actions():
            if pred(a):
                return br.commit_action(a["flat_action_id"])
        return None

    sh0 = bridge.summary()
    assert pvu._sync_us_from_gamelog_lines("http://fake", ["3", "I3"], sh0, allow_card_fallback=False) is False
    assert bridge.summary()["phase"] == "HEADLINE"
    assert bridge.summary()["decision_player"] == "US"

    # Explicit fallback must avoid Scoring cards (#1, #2, #3)!
    assert pvu._sync_us_from_gamelog_lines("http://fake", [], sh0, allow_card_fallback=True) is True
    last_act = bridge.history[-1]["action_name"]
    assert "#1 " not in last_act and "#2 " not in last_act and "#3 " not in last_act


def test_ussr_sync_us_olympic_branch_before_die_and_warsaw_ops_isolation(monkeypatch):
    """Verify two _sync_us_from_gamelog_lines invariants:
    1) US Olympic Games CHOOSE_BRANCH commits Participate BEFORE waiting_for_die so observed dice are used.
    2) US Place Influence parsing ignores USSR's Event: lines (e.g. Warsaw Pact Formed*)."""
    import scripts.play_ussr_vs_steam_ai as pvu

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 2,
            "ar": 1,
            "phase": "ACTION_ROUND",
            "decision_player": "USSR",
            "vp": 0,
            "defcon": 4,
            "us_hand": [23, 25, 27, 29, 30, 31],
            "ussr_hand": [20, 15, 14, 13, 11, 10],
            "preserve_existing": False,
        }
    )
    # USSR plays #20 Olympic Games as EVENT -> shadow transitions to US CHOOSE_BRANCH (Participate vs Boycott)
    for a in bridge.legal_actions():
        if a.get("target_card_id") == 20:
            bridge.commit_action(a["flat_action_id"])
            break
    for a in bridge.legal_actions():
        if a.get("semantic_button") == "play_mode_event":
            bridge.commit_action(a["flat_action_id"])
            break
    assert bridge.summary()["decision_player"] == "US"
    assert bridge.summary()["decision_type"] == "CHOOSE_BRANCH"

    die_calls: list[tuple[int, int]] = []

    def _fake_req(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(payload["flat_action_id"])}
        if url.endswith("/commit_die_roll"):
            die_calls.append((int(payload["roller_die"]), int(payload.get("opp_die", 0))))
            return {"record": bridge.commit_die_roll(payload["roller_die"], payload.get("opp_die", 0))}
        return {"ok": True}

    def _fake_commit(_u, pred, _lbl):
        for a in bridge.legal_actions():
            if pred(a):
                return bridge.commit_action(a["flat_action_id"])
        return None

    monkeypatch.setattr(pvu, "_req", _fake_req)
    monkeypatch.setattr(pvu, "_commit_legal", _fake_commit)

    ok = pvu._sync_us_from_gamelog_lines(
        "http://fake",
        ["OLYMPIC GAMES", "Result Summary", "USSR Wins!"],
        bridge.summary(),
        modal_card_id=20,
        modal_mode="event",
        modal_die=1,
        modal_opp_die=6,
    )
    assert ok is True
    # Since USSR sponsored Olympic Games, actor is USSR -> modal (US=1, USSR=6) is swapped to (roller=6, opp=1)
    assert die_calls and die_calls[0] == (6, 1)

    # Part 2: Warsaw Pact Formed* played by US for Ops (OPS_FIRST / EVENT_FIRST):
    # USSR's `Event:` placement lines (`USSR +2 in Yugoslavia`) must NOT hijack US's `Place Influence` Ops!
    bridge2 = _make_test_bridge()
    bridge2.import_board_state(
        {
            "turn": 3,
            "ar": 6,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": 0,
            "defcon": 4,
            "countries": {"7": [4, 0], "10": [3, 0], "18": [0, 1], "33": [1, 0]},
            "us_hand": [16, 23, 25, 27, 29],
            "ussr_hand": [15, 14, 13, 11, 10],
            "preserve_existing": False,
        }
    )

    def _fake_req2(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return bridge2.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge2.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge2.ensure_card_in_hand(
                payload["side"], payload["card_id"], force_from_opp=bool(payload.get("force_from_opp", False))
            )
        if url.endswith("/commit_action"):
            return {"record": bridge2.commit_action(payload["flat_action_id"])}
        return {"ok": True}

    def _fake_commit2(_u, pred, _lbl):
        for a in bridge2.legal_actions():
            if pred(a):
                return bridge2.commit_action(a["flat_action_id"])
        return None

    monkeypatch.setattr(pvu, "_req", _fake_req2)
    monkeypatch.setattr(pvu, "_commit_legal", _fake_commit2)
    warsaw_lines = [
        "Warsaw Pact Formed*",
        "Place Influence",
        "US +3 in India",
        "Event: Warsaw Pact Formed*",
        "USSR +2 in Yugoslavia",
        "USSR +2 in Poland",
    ]
    assert pvu._sync_us_from_gamelog_lines("http://fake", warsaw_lines, bridge2.summary()) is True
    us_acts = [h["action_name"] for h in bridge2.history if h.get("side") == "US"]
    assert not any("Yugoslavia" in a or "Poland" in a for a in us_acts), f"USSR Event lines leaked into US Ops: {us_acts}"


def test_shadow_cancel_unavailable_space_supports_ussr():
    """ShadowEngineBridge.cancel_unavailable_space must roll back uncommitted USSR ACTION_ROUND SelectCard
    and mark USSR Space Race attempts exhausted for the turn."""
    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 2,
            "ar": 1,
            "phase": "ACTION_ROUND",
            "decision_player": "USSR",
            "vp": 0,
            "defcon": 4,
            "us_hand": [23, 25, 27, 29, 30, 31],
            "ussr_hand": [22, 15, 14, 13, 11, 10],
            "preserve_existing": False,
        }
    )
    sel_act = next(a for a in bridge.legal_actions() if a.get("target_card_id") == 22)
    bridge.commit_action(sel_act["flat_action_id"])
    assert bridge.summary()["decision_player"] == "USSR"
    assert bridge.summary()["decision_type"] == "SELECT_PLAY_MODE"

    res = bridge.cancel_unavailable_space()
    assert res["ok"] is True
    assert res["side"] == "USSR"
    assert res["cancelled_card_id"] == 22
    assert bridge.summary()["decision_player"] == "USSR"
    assert bridge.summary()["decision_type"] == "SELECT_CARD"

    # Re-selecting #22 must NO LONGER offer Space Race this turn!
    sel_act2 = next(a for a in bridge.legal_actions() if a.get("target_card_id") == 22)
    bridge.commit_action(sel_act2["flat_action_id"])
    sems = {a.get("semantic_button") for a in bridge.legal_actions()}
    assert "play_mode_space" not in sems


def test_ussr_sync_us_triggered_war_event_injects_observed_die(monkeypatch):
    """Exact T1 AR4 Arab-Israeli War regression: when US AI plays a USSR War card (#13) as
    EVENT_FIRST and Playdek shows war_result with die=6, _sync_us_from_gamelog_lines must
    immediately inject roller_die=6 even though waiting_for_die.actor == 'USSR'."""
    import scripts.play_ussr_vs_steam_ai as pvu

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 1,
            "ar": 4,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": -5,
            "defcon": 3,
            "countries": {"23": [1, 0], "29": [0, 2], "21": [0, 0], "22": [0, 1]},
            "us_hand": [13, 23, 25, 27, 29],
            "ussr_hand": [15, 14, 11, 10, 8],
            "preserve_existing": False,
        }
    )
    die_calls: list[tuple[int, int]] = []

    def _fake_req(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(
                payload["side"], payload["card_id"], force_from_opp=bool(payload.get("force_from_opp", False))
            )
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(payload["flat_action_id"])}
        if url.endswith("/commit_die_roll"):
            die_calls.append((int(payload["roller_die"]), int(payload.get("opp_die", 0))))
            return {"record": bridge.commit_die_roll(payload["roller_die"], payload.get("opp_die", 0))}
        return {"ok": True}

    def _fake_commit(_u, pred, _lbl):
        for a in bridge.legal_actions():
            if pred(a):
                return bridge.commit_action(a["flat_action_id"])
        return None

    monkeypatch.setattr(pvu, "_req", _fake_req)
    monkeypatch.setattr(pvu, "_commit_legal", _fake_commit)

    ok = pvu._sync_us_from_gamelog_lines(
        "http://fake",
        ["ARAB-ISRAELI WAR", "Result Summary", "Israel", "VICTORY!"],
        bridge.summary(),
        modal_card_id=13,
        modal_mode="event",
        modal_country_id=23,
        modal_die=6,
    )
    assert ok is True
    assert die_calls and die_calls[0] == (6, 0)


def test_pan_map_for_country_retries_when_animation_locks_first_drag(monkeypatch):
    """Exact mid-burst Argentina regression: if Playdek's prior influence chip-flight animation
    locks camera dragging on drag #1 (detect_camera_dy stays +0.011), _pan_map_for_country MUST
    wait and actually retry drag #2 instead of faking cur_dy = fallback_dy (-0.0828)!"""
    import scripts.play_vs_steam_ai as pvs

    dummy = np.zeros((1280, 2048, 3), dtype=np.uint8)
    drags: list[tuple[float, float, float, float]] = []
    dy_seq = iter([0.0113, -0.0828])

    monkeypatch.setattr(
        pvs,
        "_drag_norm",
        lambda _u, x0, y0, x1, y1, **_kw: drags.append((x0, y0, x1, y1)) or True,
    )
    monkeypatch.setattr(pvs, "_capture_raw", lambda _u: dummy)
    monkeypatch.setattr(pvs, "detect_camera_dy", lambda _f: next(dy_seq))
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    new_dy, pan_dir = pvs._pan_map_for_country("http://fake", ny=0.808, cam_dy=0.0113)
    assert len(drags) == 2, f"Expected 2 real drags (retry after locked drag #1), got {len(drags)}"
    assert pan_dir == "up"
    assert abs(new_dy - (-0.0828)) < 1e-4

    # And if ALL 4 drags are locked, return the REAL dy (+0.0113), NEVER a fake fallback_dy!
    drags.clear()
    monkeypatch.setattr(pvs, "detect_camera_dy", lambda _f: 0.0113)
    stuck_dy, _ = pvs._pan_map_for_country("http://fake", ny=0.808, cam_dy=0.0113)
    assert len(drags) == 4
    assert abs(stuck_dy - 0.0113) < 1e-4


def test_us_headline_gamelog_slices_only_ussr_event_section(monkeypatch):
    """Exact T3 Headline regression: when Headline Game Log contains BOTH US's East European Unrest
    and USSR's Socialist Governments, _sync_ussr_from_gamelog_lines must slice strictly the
    'Event: Socialist Governments' block and apply its exact Western Europe removals."""
    import scripts.play_vs_steam_ai as pvs

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 3,
            "ar": 0,
            "phase": "HEADLINE",
            "decision_player": "US",
            "vp": -7,
            "defcon": 3,
            "countries": {
                "1": [3, 0],   # UK
                "8": [2, 2],   # France
                "10": [3, 0],  # Italy
                "14": [0, 3],  # East Germany
                "15": [0, 3],  # Poland
                "19": [0, 1],  # Romania
            },
            "us_hand": [29, 26, 2, 3, 8, 9, 24, 10],
            "ussr_hand": [7, 22, 21, 1, 14, 4, 16, 15],
            "preserve_existing": False,
        }
    )
    bridge.sync_board_countries({"1": [3, 0], "8": [2, 2], "10": [3, 0], "14": [0, 3], "15": [0, 3], "19": [0, 1]})
    # US headlines #29 East European Unrest, USSR headlines #7 Socialist Governments -> US resolves #29 first
    for cid in (29, 7):
        act = next(a for a in bridge.legal_actions() if a.get("target_card_id") == cid)
        bridge.commit_action(act["flat_action_id"])
    while bridge.summary()["decision_player"] == "US" and int(bridge.summary()["resolving_card_id"]) == 29:
        bridge.commit_action(bridge.legal_actions()[0]["flat_action_id"])
    assert bridge.summary()["phase"] == "HEADLINE"
    assert bridge.summary()["decision_player"] == "USSR"
    assert int(bridge.summary()["resolving_card_id"]) == 7

    def _fake_req(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(payload["flat_action_id"])}
        return {"ok": True}

    def _fake_commit(_u, pred, _lbl):
        for a in bridge.legal_actions():
            if pred(a):
                return bridge.commit_action(a["flat_action_id"])
        return None

    monkeypatch.setattr(pvs, "_req", _fake_req)
    monkeypatch.setattr(pvs, "_commit_legal", _fake_commit)

    hl_lines = [
        "Turn 3, Headline Phase",
        "Event: East European Unrest",
        "USSR -1 in Poland [0][2]",
        "USSR -1 in East Germany [0][2]",
        "USSR -1 in Romania [0][0]",
        "Event: Socialist Governments",
        "US -2 in France [0][2]",
        "US -1 in Italy [2][0]",
    ]
    assert pvs._sync_ussr_from_gamelog_lines("http://fake", hl_lines, bridge.summary()) is True
    ussr_acts = [h["action_name"] for h in bridge.history if h.get("side") == "USSR" and "PointNode" in h["action_name"]]
    assert ussr_acts == ["PointNode #8 (France)", "PointNode #8 (France)", "PointNode #10 (Italy)"]



def test_finish_us_substeps_avoids_battleground_at_defcon2(monkeypatch):
    """Exact T7 AR7 Che (#107) regression: when finishing an unobserved US COUP substep at DEFCON=2,
    `_finish_current_us_card_substeps` must pick a non-battleground country (e.g. Cameroon #56) instead of
    legal[0] battleground Algeria (#47), so shadow never hits a phantom DEFCON-1 thermonuclear terminal!"""
    import scripts.play_ussr_vs_steam_ai as pvu

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 7,
            "ar": 7,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": -5,
            "defcon": 2,
            "us_hand": [107, 103],
            "ussr_hand": [85, 80],
            "preserve_existing": False,
        }
    )
    bridge.sync_board_countries({"47": [0, 3], "56": [0, 2], "74": [2, 0], "14": [0, 3], "7": [4, 0]})
    # US selects Che (#107) and plays for OPS_COUP (3 Ops) at DEFCON 2 -> POINT_NODE with battleground Algeria (#47) first!
    bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("target_card_id") == 107)["flat_action_id"])
    bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("semantic_button") == "play_mode_ops_coup")["flat_action_id"])
    assert bridge.summary()["decision_player"] == "US"
    assert bridge.summary()["decision_type"] == "POINT_NODE"

    def _fake_req(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(payload["flat_action_id"])}
        if url.endswith("/commit_die_roll"):
            return {"record": bridge.commit_die_roll(payload["roller_die"], payload.get("opp_die", 0))}
        raise AssertionError(f"Unexpected call: {url} {payload}")

    monkeypatch.setattr(pvu, "_req", _fake_req)
    pvu._finish_current_us_card_substeps("http://mock")
    sh = bridge.summary()
    assert sh["is_terminal"] is False, f"Triggered phantom DEFCON-1 terminal: {sh.get('ending_reason')}"
    assert sh["defcon"] == 2


def test_sync_us_grain_sales_return_card_preserves_ussr_hand(monkeypatch):
    """Exact T8 Headline Grain Sales to Soviets (#67) regression: when US plays #67 and Playdek's coup modal
    shows card=#67 (meaning US chose 'Return It' and used Grain Sales's 2 Ops), `_sync_us_from_gamelog_lines`
    must commit `confirm_done` first so USSR's drawn card (e.g. Star Wars #85) stays in USSR's hand!"""
    import scripts.play_ussr_vs_steam_ai as pvu

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 8,
            "ar": 1,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": -5,
            "defcon": 3,
            "countries": {"74": [0, 3], "14": [0, 3], "7": [4, 0]},
            "us_hand": [67, 103],
            "ussr_hand": [85, 80],
            "preserve_existing": False,
        }
    )
    bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("target_card_id") == 67)["flat_action_id"])
    bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("semantic_button") == "play_mode_event")["flat_action_id"])
    assert bridge.summary()["resolving_card_id"] == 67

    def _fake_req(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(payload["flat_action_id"])}
        if url.endswith("/commit_die_roll"):
            return {"record": bridge.commit_die_roll(payload["roller_die"], payload.get("opp_die", 0))}
        return {"ok": True}

    def _fake_commit(_u, pred, _lbl):
        for a in bridge.legal_actions():
            if pred(a):
                return bridge.commit_action(a["flat_action_id"])
        return None

    monkeypatch.setattr(pvu, "_req", _fake_req)
    monkeypatch.setattr(pvu, "_commit_legal", _fake_commit)

    ok = pvu._sync_us_from_gamelog_lines(
        "http://mock",
        ["GRAIN SALES TO SOVIETS", "Coup Result", "Colombia"],
        bridge.summary(),
        modal_card_id=67,
        modal_mode="coup",
        modal_country_id=74,
        modal_die=2,
    )
    assert ok is True
    assert set(bridge.get_hand_ids("USSR")) == {85, 80}, f"USSR lost returned card: {bridge.get_hand_ids('USSR')}"


def test_classify_playdek_screen_detects_turn10_final_scoring_as_game_over():
    """Turn 10 FINAL SCORING summary modal (with top HUD still visible behind it) must classify as `game_over`,
    while an in-game card preview mentioning 'Final Scoring' (e.g. Formosan Resolution*) must stay `in_game`."""
    from alpha_struggle.steam_bridge.playdek_menu import classify_playdek_screen

    final_scoring_lines = [
        "AI Player",
        "NEXT PROJECT: 2 OPS: Roll 1-3",
        "End of Turn",
        "FINAL SCORING",
        "Click on a region for details",
        "Central America",
        "Europe",
        "Middle East",
        "South America",
        "Africa",
        "Asia",
        "DONE",
        "PLAYER HAND",
        "Game Log",
    ]
    assert classify_playdek_screen(final_scoring_lines) == "game_over"

    formosan_preview_lines = [
        "EARLY WAR",
        "FORMOSAN RESOLUTION*",
        "If US controls Taiwan at Final Scoring, count Taiwan as a Battleground.",
        "Place Influence",
        "PLAYER HAND",
    ]
    assert classify_playdek_screen(formosan_preview_lines) == "in_game"


def test_exit_current_game_clicks_done_on_turn10_final_scoring(monkeypatch):
    """`exit_current_game` on Turn 10 FINAL SCORING must click Playdek's red DONE button cleanly."""
    from alpha_struggle.steam_bridge import playdek_menu as pm

    dummy = np.zeros((900, 1600, 3), dtype=np.uint8)
    screens = iter([
        ("game_over", [("FINAL SCORING", 0.99, [0.50, 0.17]), ("DONE", 0.99, [0.942, 0.727])]),
        ("offline_game_list", [("OFFLINE GAME LIST", 0.99, [0.20, 0.10]), ("CREATE GAME", 0.99, [0.18, 0.71])]),
    ])
    clicks: list[tuple[float, float, str]] = []

    monkeypatch.setattr(pm, "_http_json", lambda _u, _b=None, method="POST": {"ok": True})
    monkeypatch.setattr(pm, "_capture_raw", lambda _u: dummy)
    monkeypatch.setattr(pm, "detect_playdek_screen", lambda _p, _f: next(screens))
    monkeypatch.setattr(pm, "_click", lambda _u, nx, ny, lbl: clicks.append((nx, ny, lbl)) or {"ok": True})
    monkeypatch.setattr(pm.time, "sleep", lambda _s: None)

    assert pm.exit_current_game("http://hud", object(), forfeit=True, log_fn=lambda _m: None) is True
    assert len(clicks) == 1
    assert abs(clicks[0][0] - 0.942) < 1e-3 and abs(clicks[0][1] - 0.727) < 1e-3


def test_sync_us_from_gamelog_finishes_leftover_blockade_select_card(monkeypatch):
    """Exact T2 AR2 Game-2 regression: USSR plays Blockade (#10) under Red Scare/Purge (#31), leaving shadow at
    US `SELECT_CARD` (resolving_card_id=10). When US next plays Duck and Cover (#4, only 2 Ops under Purge),
    `_sync_us_from_gamelog_lines` must finish Blockade's leftover substep first so #4 commits on attempt 1!"""
    import scripts.play_ussr_vs_steam_ai as pvu

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 2,
            "ar": 2,
            "phase": "ACTION_ROUND",
            "decision_player": "USSR",
            "vp": -2,
            "defcon": 2,
            "us_hand": [34, 4, 2, 17],
            "ussr_hand": [10, 21, 12, 14],
            "preserve_existing": False,
        }
    )
    bridge.sync_board_countries({"7": [4, 0], "71": [0, 3], "14": [0, 3], "15": [0, 4]})
    bridge.sync_active_effects([31], purge_us=True)  # Red Scare/Purge active on US -> #4 is 2 Ops, #34 is 3 Ops
    # USSR plays Blockade (#10) as Event -> shadow waits on US SELECT_CARD with resolving_card_id=10!
    bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("target_card_id") == 10)["flat_action_id"])
    bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("semantic_button") == "play_mode_event")["flat_action_id"])
    assert bridge.summary()["decision_player"] == "US"
    assert bridge.summary()["decision_type"] == "SELECT_CARD"
    assert bridge.summary()["resolving_card_id"] == 10

    def _fake_req(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(
                payload["side"], payload["card_id"], force_from_opp=bool(payload.get("force_from_opp", False))
            )
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(payload["flat_action_id"])}
        if url.endswith("/commit_die_roll"):
            return {"record": bridge.commit_die_roll(payload["roller_die"], payload.get("opp_die", 0))}
        return {"ok": True}

    def _fake_commit(_u, pred, _lbl):
        for a in bridge.legal_actions():
            if pred(a):
                return bridge.commit_action(a["flat_action_id"])
        return None

    monkeypatch.setattr(pvu, "_req", _fake_req)
    monkeypatch.setattr(pvu, "_commit_legal", _fake_commit)

    ok = pvu._sync_us_from_gamelog_lines(
        "http://mock",
        ["DuckandCover", "Realignment(3Ops):", "Target:Cuba", "USSRrolls6(+1)=7", "USrolls3(+1)=4"],
        bridge.summary(),
        modal_card_id=4,
        modal_mode="realign",
        modal_country_id=71,
        modal_die=3,
        modal_opp_die=6,
    )
    assert ok is True
    # Duck and Cover (#4) has 2 Ops under Red Scare/Purge: after Roll #1, Blockade (#10) is cleared,
    # #4 is committed, and shadow stays in US POINT_NODE awaiting Roll #2!
    assert bridge.summary()["decision_player"] == "US"
    assert bridge.summary()["decision_type"] == "POINT_NODE"
    assert pvu._sync_us_from_gamelog_lines(
        "http://mock",
        [],
        bridge.summary(),
        modal_card_id=4,
        modal_mode="realign",
        modal_country_id=71,
        modal_die=2,
        modal_opp_die=5,
    )
    assert bridge.summary()["decision_player"] == "USSR"
    assert 4 not in bridge.get_hand_ids("US")
    assert bridge.summary()["ar"] == 3


def test_detect_camera_dy_handles_dimmed_defcon3_europe_banner():
    """Exact T3 AR1 Online regression: during DEFCON<=3 'Select Coup Country', Playdek dims the locked
    Europe banner so smoothed saturation drops to ~0.23 while ocean flanks stay ~0.004.
    `detect_camera_dy` must still recover the exact Nordics offset (+0.104) instead of returning 0.0!"""
    from alpha_struggle.steam_bridge.playdek_ui import detect_camera_dy

    # 16:9 1600x900 pale ocean background (low saturation ~20, gray ~140)
    frame = np.full((900, 1600, 3), (150, 145, 130), dtype=np.uint8)
    # Dimmed Europe ribbon at y=0.324 (dy = 0.324 - 0.220 = +0.104), 5px tall -> smoothed peak ~0.23..0.28
    y_px = int(round(0.324 * 900))
    frame[y_px - 2 : y_px + 3, int(0.316 * 1600) : int(0.365 * 1600)] = (145, 85, 65)  # dimmed blue-purple BGR (S~140, V~145)
    dy = detect_camera_dy(frame)
    assert abs(dy - 0.104) < 0.012, f"Expected ~+0.104 on dimmed DEFCON-3 Europe banner, got {dy}"

    # Tall saturated modal/overlay (not an isolated thin ribbon) must still return 0.0!
    modal = np.full((900, 1600, 3), (145, 85, 65), dtype=np.uint8)
    assert detect_camera_dy(modal) == 0.0


def test_classify_playdek_screen_shuttle_diplomacy_and_forfeit_with_summit_in_hand():
    """Exact T4 AR2 & T5 AR2 Online regressions:
    (1) Shuttle Diplomacy preview mentioning 'Final Scoring' with OCR typo 'Onponent' must stay `in_game`.
    (2) 'GAME RESULTS: ... vanquishes ... You have Forfeited the Game!' with 'SUMMIT' in bottom hand tray
        must ALWAYS classify as `game_over` (never masked by `is_card_preview` matching 'summit')!"""
    from alpha_struggle.steam_bridge.playdek_menu import classify_playdek_screen

    shuttle_lines = [
        "AR2:US",
        "33:23",
        "WaitingforOnponenttodecide.",
        "MIDWAR",
        "SHUTTLE",
        "DIPLOMACY",
        "Play in front of US player. During the next Scoring of the Middle East or Asia (which may not be Final Scoring), subtract one Battleground.",
    ]
    assert classify_playdek_screen(shuttle_lines) == "in_game"

    forfeit_with_summit_lines = [
        "AR2:US",
        "27:25",
        "00:00",
        "GAME",
        "RESULTS:",
        "american bot",
        "through honor and courage, vanquishes the forces of",
        "sovietunion_robot",
        "You have Forfeited the Game!",
        "PLAYER HAND",
        "THE CHINA CARD",
        "SUMMIT",
        "BEAR TRAP*",
    ]
    assert classify_playdek_screen(forfeit_with_summit_lines) == "game_over"


def test_ocr_crop_cached_deduplicates_identical_crops():
    """`ScreenPerceptor.ocr_crop_cached` must run the underlying OCR callable only once per unique crop."""
    from alpha_struggle.steam_bridge.perception import ScreenPerceptor

    calls = {"n": 0}

    def _fake_ocr(_img, use_cls=False):
        calls["n"] += 1
        return [([[0, 0], [10, 0], [10, 10], [0, 10]], "07", 0.99)], None

    p = ScreenPerceptor()
    p._ocr = _fake_ocr
    crop = np.full((60, 80, 3), (30, 40, 180), dtype=np.uint8)
    r1 = p.ocr_crop_cached(crop, tag="vp48")
    r2 = p.ocr_crop_cached(crop.copy(), tag="vp48")
    assert r1 == r2 and len(r1) == 1
    assert calls["n"] == 1


def test_classify_playdek_modal_view_hand_beats_scoring_result():
    """Exact T6 Headline Lone Gunman (#62) regression: an Opponent's Hand reveal modal containing
    'Asia Scoring' or battleground/non-battleground card text must classify as `view_hand`, NEVER `scoring_result`!"""
    from alpha_struggle.steam_bridge.playdek_ui import classify_playdek_modal

    lone_gunman_hand = [
        "OPPONENT'S HAND",
        "ASIA SCORING",
        "Battleground",
        "Non-Battleground",
        "SPECIAL RELATIONSHIP",
        "SALT NEGOTIATIONS",
    ]
    assert classify_playdek_modal(lone_gunman_hand) == "view_hand"


def test_inspect_modal_scoring_result_strictly_matches_scoring_cards(monkeypatch):
    """Exact T5 AR3 Central America Scoring (#37) regression: a scoring_result modal with 3-line
    'CENTRAL / AMERICA / SCORING' must return card_id=37 (Central America Scoring), NEVER #74 (The Voice of America)!"""
    import scripts.play_ussr_vs_steam_ai as pvu

    dummy = np.zeros((900, 1600, 3), dtype=np.uint8)
    boxes = [
        ("SCORING REGION", 0.99, [0.50, 0.20]),
        ("CENTRAL", 0.98, [0.35, 0.34]),
        ("AMERICA", 0.98, [0.35, 0.37]),
        ("SCORING", 0.98, [0.35, 0.40]),
        ("Battleground", 0.97, [0.60, 0.36]),
        ("Non-Battleground", 0.97, [0.60, 0.42]),
        ("Total Points", 0.98, [0.60, 0.56]),
    ]
    monkeypatch.setattr(pvu, "ocr_roi", lambda _p, _f, _roi: boxes)
    kind, _lines, cid, _cty, _d1, _d2 = pvu._inspect_modal(object(), dummy, turn=5, roller_side="US")
    assert kind == "scoring_result"
    assert cid == 37, f"Expected Central America Scoring (#37), got #{cid}"


def test_read_space_and_milops_scales_for_16_9_1920x1080():
    """At widescreen 16:9 (1920x1080), read_space_and_milops must scale around x=0.5 so blue US HUD
    background at x=0.293..0.312 is not miscounted as extra US Space Race pips."""
    from scripts.import_steam_state import read_space_and_milops

    h, w = 1080, 1920
    frame = np.full((h, w, 3), (80, 80, 80), dtype=np.uint8)
    # Bright blue US top-bar background on the left of the 16:9 Space widget (x=0.28..0.31)
    frame[int(0.05 * h) : int(0.075 * h), int(0.28 * w) : int(0.31 * w)] = (200, 90, 20)
    # Draw exactly 2 USSR red pips and 4 US blue pips at 16:9 scaled positions (sx_hud = 1.6 / (16/9) = 0.9)
    sx = 1.60 / (16.0 / 9.0)
    for i in range(4):
        cx = 0.5 + (0.293 + (i + 0.5) * 0.0170 - 0.5) * sx
        x0, x1 = int((cx - 0.005 * sx) * w), int((cx + 0.005 * sx) * w)
        frame[int(0.064 * h) : int(0.069 * h), x0:x1] = (210, 95, 25)  # US blue pip
        if i < 2:
            frame[int(0.053 * h) : int(0.058 * h), x0:x1] = (25, 35, 210)  # USSR red pip
    res = read_space_and_milops(frame)
    assert res["us_space"] == 4 and res["ussr_space"] == 2


def test_sync_us_un_intervention_paired_card_commits_all_3_ops(monkeypatch):
    """Exact Match-1 T3 AR5 cross-log diff regression: US plays UN Intervention (#32) Event paired with
    De-Stalinization* (#33) for 3 Ops Influence in Cuba. `_sync_us_from_gamelog_lines` must choose EVENT
    for #32, commit paired card #33, and apply all 3 Ops in Cuba (removing #33 from US hand)!"""
    import scripts.play_ussr_vs_steam_ai as pvu

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 3,
            "ar": 5,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": 3,
            "defcon": 2,
            "us_hand": [32, 33, 28, 103],
            "ussr_hand": [27, 8, 9],
            "preserve_existing": False,
        }
    )
    bridge.sync_board_countries({"71": [0, 0], "70": [1, 2], "14": [0, 3], "7": [4, 0]})

    def _fake_req(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(
                payload["side"], payload["card_id"], force_from_opp=bool(payload.get("force_from_opp", False))
            )
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(payload["flat_action_id"])}
        return {"ok": True}

    def _fake_commit(_u, pred, _lbl):
        for a in bridge.legal_actions():
            if pred(a):
                return bridge.commit_action(a["flat_action_id"])
        return None

    monkeypatch.setattr(pvu, "_req", _fake_req)
    monkeypatch.setattr(pvu, "_commit_legal", _fake_commit)

    lines = [
        "UNIntervention",
        "Event:UNIntervention",
        "USplaysDe-Stalinization*",
        "PlaceInfluence",
        "(3Ops):",
        "US+3inCuba[3][0]",
    ]
    ok = pvu._sync_us_from_gamelog_lines("http://mock", lines, bridge.summary())
    assert ok is True
    sh = bridge.summary()
    assert sh["decision_player"] == "USSR"
    assert sh["ar"] == 6
    assert 33 not in bridge.get_hand_ids("US"), "Paired De-Stalinization (#33) should have been played!"
    assert sh["countries"].get("71") == [3, 0], f"Expected Cuba=[3, 0], got {sh['countries'].get('71')}"


def test_sync_us_multi_roll_realignment_preserves_all_3_rolls(monkeypatch):
    """T3 AR3 Match 1: US East European Unrest (#29, 3 Ops) Realign Cuba x3 (2/1, 3/5, 1/4) must sync all 3 rolls."""
    from scripts import play_ussr_vs_steam_ai as pvu

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 3,
            "ar": 3,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": 3,
            "defcon": 2,
            "us_hand": [29, 106, 32, 33],
            "ussr_hand": [22, 1, 27],
            "preserve_existing": False,
        }
    )
    bridge.sync_board_countries({"71": [0, 3], "70": [1, 2], "14": [0, 3], "7": [4, 0]})

    def _fake_req(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(
                payload["side"], payload["card_id"], force_from_opp=bool(payload.get("force_from_opp", False))
            )
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(payload["flat_action_id"])}
        if url.endswith("/commit_die_roll"):
            return {"record": bridge.commit_die_roll(int(payload["roller_die"]), int(payload.get("opp_die", 0)))}
        if url.endswith("/sync_board_countries"):
            return bridge.sync_board_countries(payload["countries"])
        return {"ok": True}

    def _fake_commit(_u, pred, _lbl):
        for a in bridge.legal_actions():
            if pred(a):
                return bridge.commit_action(a["flat_action_id"])
        return None

    monkeypatch.setattr(pvu, "_req", _fake_req)
    monkeypatch.setattr(pvu, "_commit_legal", _fake_commit)

    # Roll #1: Cuba (US adj +1, USSR more inf +1): 2+1=3 vs 1+1=2 -> USSR loses 1 influence (3 -> 2),
    # and shadow MUST stay in US POINT_NODE for Rolls #2 & #3!
    assert pvu._sync_us_from_gamelog_lines(
        "http://mock", [], bridge.summary(), modal_card_id=29, modal_mode="realign", modal_country_id=71, modal_die=2, modal_opp_die=1
    )
    sh1 = bridge.summary()
    assert sh1["decision_player"] == "US"
    assert sh1["decision_type"] == "POINT_NODE"
    assert sh1["countries"].get("71") == [0, 2]

    # Roll #2: Cuba 3 vs 5 (even with missing/glitched modal_card_id=None!) -> stays in US POINT_NODE for Roll #3!
    assert pvu._sync_us_from_gamelog_lines(
        "http://mock", [], sh1, modal_card_id=None, modal_mode="realign", modal_country_id=71, modal_die=3, modal_opp_die=5
    )
    sh2 = bridge.summary()
    assert sh2["decision_player"] == "US"
    assert sh2["decision_type"] == "POINT_NODE"

    # Roll #3: Cuba 4 vs 1 -> wipes last USSR influence in Cuba and advances cleanly to USSR AR4!
    assert pvu._sync_us_from_gamelog_lines(
        "http://mock", [], sh2, modal_card_id=29, modal_mode="realign", modal_country_id=71, modal_die=4, modal_opp_die=1
    )
    sh3 = bridge.summary()
    assert sh3["decision_player"] == "USSR"
    assert sh3["ar"] == 4
    assert sh3["countries"].get("71", [0, 0]) == [0, 0]


def test_sync_us_war_result_modal_preserves_remaining_ops_for_gamelog(monkeypatch):
    """T1 AR1 Match 1: US Korean War (#11) war_result must NOT dump 2 Ops into Canada before Game Log syncs real Ops."""
    from scripts import play_ussr_vs_steam_ai as pvu

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 1,
            "ar": 1,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": 0,
            "defcon": 4,
            "us_hand": [11, 31, 104, 12],
            "ussr_hand": [32, 4, 8, 10],
            "preserve_existing": False,
        }
    )
    bridge.sync_board_countries({"0": [2, 0], "8": [3, 0], "44": [1, 0], "43": [0, 3], "7": [4, 0], "14": [0, 3]})

    def _fake_req(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(
                payload["side"], payload["card_id"], force_from_opp=bool(payload.get("force_from_opp", False))
            )
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(payload["flat_action_id"])}
        if url.endswith("/commit_die_roll"):
            return {"record": bridge.commit_die_roll(int(payload["roller_die"]), int(payload.get("opp_die", 0)))}
        if url.endswith("/sync_board_countries"):
            return bridge.sync_board_countries(payload["countries"])
        return {"ok": True}

    def _fake_commit(_u, pred, _lbl):
        for a in bridge.legal_actions():
            if pred(a):
                return bridge.commit_action(a["flat_action_id"])
        return None

    monkeypatch.setattr(pvu, "_req", _fake_req)
    monkeypatch.setattr(pvu, "_commit_legal", _fake_commit)

    # 1. Live war_result modal for #11 Korean War (die=6) resolves Event & leaves shadow in US SELECT_OP_MODE!
    assert pvu._sync_us_from_gamelog_lines(
        "http://mock", [], bridge.summary(), modal_card_id=11, modal_mode="event", modal_country_id=44, modal_die=6
    )
    sh1 = bridge.summary()
    assert sh1["decision_player"] == "US"
    assert sh1["decision_type"] == "SELECT_OP_MODE"
    assert sh1["countries"].get("0") == [2, 0], "Canada must NOT receive phantom dumped Ops!"

    # 2. Subsequent US Game Log replays the real 2 Ops (France +1, South Korea +1) cleanly!
    gl_lines = [
        "KoreanWar*",
        "Event:KoreanWar*",
        "USSRrolls6",
        "PlaceInfluence(2Ops):",
        "US+1inFrance[4][0]",
        "US+1inSouthKorea[1][1]",
    ]
    assert pvu._sync_us_from_gamelog_lines("http://mock", gl_lines, sh1)
    sh2 = bridge.summary()
    assert sh2["decision_player"] == "USSR"
    assert sh2["ar"] == 2
    assert sh2["countries"].get("0") == [2, 0]
    assert sh2["countries"].get("8") == [4, 0]


def test_sync_live_hud_scalars_skips_mid_event_vp_bounce(monkeypatch):
    """Exact Match-1 T3 Headline Special Relationship (#105) regression: ts_engine awards +2 VP at event entry
    before Playdek commits the target click, so _sync_live_hud_scalars must skip syncing while resolving_card_id != 0."""
    import scripts.play_vs_steam_ai as pvs

    calls: list[dict] = []
    monkeypatch.setattr(pvs, "_req", lambda url, body=None, **_kw: calls.append(body) or {"ok": True})

    shadow_mid_event = {
        "decision_player": "US",
        "decision_type": "POINT_NODE",
        "phase": "HEADLINE",
        "turn": 3,
        "vp": 3,
        "defcon": 3,
        "resolving_card_id": 105,
        "waiting_for_die": None,
    }
    pvs._sync_live_hud_scalars("http://fake", {"vp": 1, "defcon": 3, "turn": 3}, shadow_mid_event, my_side="US")
    assert calls == [], f"Must not revert VP mid-event (resolving_card_id=105), got calls={calls}"


def test_event_confirm_card_matches_missile_envy_give_and_exchange():
    """event_confirm_card must match Missile Envy right-panel confirm buttons ('Give Card', 'Exchange', 'Trade', 'Swap')."""
    from alpha_struggle.steam_bridge.playdek_ui import match_event_choice_button

    for lbl in ("Give Card", "Exchange Card", "Trade", "Swap"):
        hit = match_event_choice_button([(lbl, 0.99, [0.86, 0.42])], "event_confirm_card")
        assert hit is not None and hit[0] == lbl


def test_accept_online_invite_switches_from_completed_and_clicks_accept(monkeypatch):
    """accept_online_invite must switch COMPLETED GAME LIST -> Active GAME LIST, click the invite
    row from the target opponent, click ACCEPT, and return True once in_game Setup is reached."""
    from alpha_struggle.steam_bridge import playdek_menu as pm

    dummy = np.zeros((1280, 2048, 3), dtype=np.uint8)
    clicks: list[tuple[float, float, str]] = []
    stages = iter(["completed", "invite_row", "accept_popup", "in_game"])
    cur = {"stage": "completed"}

    def _fake_capture(_u):
        cur["stage"] = next(stages, "in_game")
        return dummy

    def _fake_click(_u, nx, ny, lbl):
        clicks.append((nx, ny, lbl))
        return {"ok": True}

    def _fake_ocr(_p, _f, roi):
        st = cur["stage"]
        if roi[1] <= 0.02 and roi[3] <= 0.10:
            return [("COMPLETED GAME LIST", 0.99, [0.70, 0.03])] if st == "completed" else [("GAME LIST", 0.99, [0.70, 0.03])]
        if st == "completed":
            return [("american bot", 0.99, [0.20, 0.22]), ("Rating: 1677", 0.99, [0.20, 0.26]), ("CREATE GAME", 0.99, [0.18, 0.78]), ("COMPLETED GAME LIST", 0.99, [0.70, 0.03])]
        if st == "invite_row":
            return [("american bot", 0.99, [0.20, 0.22]), ("Rating: 1677", 0.99, [0.20, 0.26]), ("CREATE GAME", 0.99, [0.18, 0.78]), ("GAME LIST", 0.99, [0.70, 0.03]), ("(#3447999) - INVITED", 0.99, [0.60, 0.14]), ("sovietunion_robot", 0.99, [0.78, 0.22])]
        if st == "accept_popup":
            return [("american bot", 0.99, [0.20, 0.22]), ("Rating: 1677", 0.99, [0.20, 0.26]), ("CREATE GAME", 0.99, [0.18, 0.78]), ("sovietunion_robot", 0.99, [0.55, 0.42]), ("ACCEPT", 0.99, [0.58, 0.56]), ("DECLINE", 0.99, [0.42, 0.56])]
        return [("PLAYER HAND", 0.99, [0.12, 0.80]), ("Setup", 0.99, [0.50, 0.06]), ("Waiting for Player to decide...", 0.99, [0.50, 0.09])]

    class _FakePerc:
        def detect_hand_cards(self, _f, _roi):
            return [object()] * 8

    monkeypatch.setattr(pm, "_capture_raw", _fake_capture)
    monkeypatch.setattr(pm, "_click", _fake_click)
    monkeypatch.setattr(pm, "ocr_roi", _fake_ocr)
    monkeypatch.setattr(pm.time, "sleep", lambda _s: None)

    assert pm.accept_online_invite("http://fake", _FakePerc(), opponent="sovietunion_robot", wait_timeout_s=10.0) is True
    labels = [c[2] for c in clicks]
    assert "Switch To Active Game List" in labels
    assert "Open Online Invite/Game Row" in labels
    assert any("Accept Invite" in l for l in labels)



def test_cambridge_five_scoring_parser_and_hidden_hand_sync(monkeypatch):
    """Offline Game 2 T3 AR4 regression: US plays #104 The Cambridge Five revealing MideastScoring."""
    from scripts import play_ussr_vs_steam_ai as pvu

    assert pvu._extract_cambridge_five_scoring_ids(
        ["TheCambridgeFive", "Event:TheCambridgeFive", "USrevealsMideastScoring"]
    ) == [3]
    assert pvu._extract_cambridge_five_scoring_ids(
        ["Event:TheCambridgeFive", "US reveals Southeast Asia Scoring", "US reveals Europe Scoring"]
    ) == [2, 38]
    assert pvu._extract_cambridge_five_scoring_ids(["US has no scoring cards to reveal"]) == []
    assert 25 in pvu._countries_for_scoring_cards([3]) and 7 not in pvu._countries_for_scoring_cards([3])
    assert pvu._countries_for_scoring_cards([38]) == {34, 35, 36, 37, 38, 39, 40}

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 3,
            "ar": 4,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": -11,
            "defcon": 2,
            "us_hand": [104, 21, 22],
            "ussr_hand": [7, 19, 35],
            "preserve_existing": False,
        }
    )

    # Sync revealed Mideast Scoring (#3) into shadow US hand BEFORE committing #104 Event!
    ens = bridge.ensure_card_in_hand("US", 3, force_from_opp=False)
    assert ens["ok"] is True
    bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("target_card_id") == 104)["flat_action_id"])
    bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("semantic_button") == "play_mode_event")["flat_action_id"])
    sh = bridge.summary()
    assert sh["decision_player"] == "USSR"
    assert sh["decision_type"] == "POINT_NODE"
    assert sh["resolving_card_id"] == 104
    legal_cids = {a["target_country_id"] for a in bridge.legal_actions() if a.get("target_country_id") is not None}
    assert legal_cids == pvu._countries_for_scoring_cards([3])
    # After USSR places +1 in Iran (#25), shadow cleanly returns to US SELECT_OP_MODE for #104's 2 Ops!
    bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("target_country_id") == 25)["flat_action_id"])
    sh2 = bridge.summary()
    assert sh2["decision_player"] == "US"
    assert sh2["decision_type"] == "SELECT_OP_MODE"
    assert sh2["pending_op_card_id"] == 104


def test_sync_us_blockade_headline_discard_from_gamelog(monkeypatch):
    """Offline Game 4 T2 Headline regression: US Headlines Blockade (#10) and discards #34 Nuclear Test Ban."""
    from scripts import play_ussr_vs_steam_ai as pvu

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 2,
            "ar": 0,
            "phase": "HEADLINE",
            "decision_player": "US",
            "vp": -3,
            "defcon": 3,
            "us_hand": [10, 34, 14, 21],
            "ussr_hand": [12, 35, 5, 30],
            "preserve_existing": False,
        }
    )
    bridge.sync_board_countries({"7": [4, 0], "14": [0, 3], "15": [0, 4]})
    # Both Headline cards committed: US #10 Blockade vs USSR #12 Romanian Abdication -> shadow waits on US Blockade discard!
    bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("target_card_id") == 10)["flat_action_id"])
    bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("target_card_id") == 12)["flat_action_id"])
    assert bridge.summary()["decision_player"] == "US"
    assert bridge.summary()["decision_type"] == "SELECT_CARD"
    assert bridge.summary()["resolving_card_id"] == 10

    def _fake_req(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(
                payload["side"], payload["card_id"], force_from_opp=bool(payload.get("force_from_opp", False))
            )
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(payload["flat_action_id"])}
        return {"ok": True}

    def _fake_commit(_u, pred, _lbl):
        for a in bridge.legal_actions():
            if pred(a):
                return bridge.commit_action(a["flat_action_id"])
        return None

    monkeypatch.setattr(pvu, "_req", _fake_req)
    monkeypatch.setattr(pvu, "_commit_legal", _fake_commit)

    gl = [
        "RomanianAbdication*&Blockade*",
        "DEFCONimprovesto3",
        "USSRHeadlinesRomanian",
        "Abdication*",
        "USHeadlinesBlockade*",
        "Event:Blockade*",
        "USdiscardsNuclearTestBan",
        "Event:RomanianAbdication*",
    ]
    assert pvu._sync_us_from_gamelog_lines("http://mock", gl, bridge.summary(), allow_card_fallback=False) is True
    sh = bridge.summary()
    assert sh["phase"] == "ACTION_ROUND"
    assert sh["decision_player"] == "USSR"
    assert 34 not in bridge.get_hand_ids("US"), "US should have discarded #34 Nuclear Test Ban, not fallback #14!"
    assert 14 in bridge.get_hand_ids("US")


def test_sync_us_cia_created_headline_coup_ignores_mismatched_country_card_id(monkeypatch):
    """Match-2 T2 Headline regression: US plays #26 CIA Created and coups Vietnam (#37) with die=5;
    even if modal OCR mis-matches 'Vietnam' -> #9 Vietnam Revolts, shadow must commit Coup Vietnam die=5
    instead of draining CIA Created into Canada!"""
    from scripts import play_ussr_vs_steam_ai as pvu

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 2,
            "ar": 0,
            "phase": "HEADLINE",
            "decision_player": "US",
            "vp": 4,
            "defcon": 4,
            "us_hand": [26, 106, 2, 24],
            "ussr_hand": [7, 27, 6, 28],
            "preserve_existing": False,
        }
    )
    bridge.sync_board_countries({"0": [2, 0], "7": [2, 0], "8": [3, 0], "37": [0, 2]})
    # US #26 CIA Created vs USSR #7 Socialist Governments -> USSR removes 3 inf (France x2, WG x1) -> US SELECT_OP_MODE (#26)!
    bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("target_card_id") == 26)["flat_action_id"])
    bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("target_card_id") == 7)["flat_action_id"])
    for c_rm in (8, 8, 7):
        bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("target_country_id") == c_rm)["flat_action_id"])
    sh_cia = bridge.summary()
    assert sh_cia["decision_player"] == "US"
    assert sh_cia["decision_type"] == "SELECT_OP_MODE"
    assert sh_cia["pending_op_card_id"] == 26 or sh_cia["resolving_card_id"] == 26

    def _fake_req(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(
                payload["side"], payload["card_id"], force_from_opp=bool(payload.get("force_from_opp", False))
            )
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(payload["flat_action_id"])}
        if url.endswith("/commit_die_roll"):
            return {"record": bridge.commit_die_roll(int(payload["roller_die"]), int(payload.get("opp_die", 0)))}
        return {"ok": True}

    def _fake_commit(_u, pred, _lbl):
        for a in bridge.legal_actions():
            if pred(a):
                return bridge.commit_action(a["flat_action_id"])
        return None

    monkeypatch.setattr(pvu, "_req", _fake_req)
    monkeypatch.setattr(pvu, "_commit_legal", _fake_commit)

    # Modal OCR wrongly matched 'Vietnam' -> card=#9, while country=#37 (Vietnam) and die=5 are exact!
    assert pvu._sync_us_from_gamelog_lines(
        "http://mock",
        ["COUP RESULT", "Vietnam", "SUCCESS"],
        sh_cia,
        modal_card_id=9,
        modal_mode="coup",
        modal_country_id=37,
        modal_die=5,
    )
    sh_after = bridge.summary()
    assert sh_after["phase"] == "ACTION_ROUND"
    assert sh_after["decision_player"] == "USSR"
    assert sh_after["countries"].get("0") == [2, 0], "Canada must NOT receive drained CIA Created Ops!"
    assert sh_after["countries"].get("37") == [2, 0], f"Expected Vietnam=[2, 0] after 1-Op Coup die=5, got {sh_after['countries'].get('37')}"


def test_accept_online_invite_confirm_modal_and_withdraw_guard(monkeypatch):
    """Real Playdek Online Invite UI regression:
    1. Accidental 'Are you sure you want to withdraw from this game?' modal -> ALWAYS clicks CANCEL.
    2. Invite card header '(#3447742) - ACCEPT INVITE' + 'sovietunion_robot' -> clicks safe body (x=0.70, NOT header/X).
    3. Center modal 'Do you want to accept the game invite?' -> clicks CONFIRM -> enters game!"""
    from alpha_struggle.steam_bridge import playdek_menu as pm

    dummy = np.zeros((1280, 2048, 3), dtype=np.uint8)
    clicks: list[tuple[float, float, str]] = []
    stages = iter(["withdraw", "invite_card", "confirm_modal", "in_game"])
    cur = {"stage": "withdraw"}

    def _fake_capture(_u):
        cur["stage"] = next(stages, "in_game")
        return dummy

    def _fake_click(_u, nx, ny, lbl):
        clicks.append((nx, ny, lbl))
        return {"ok": True}

    def _fake_ocr(_p, _f, roi):
        st = cur["stage"]
        if roi[1] <= 0.02 and roi[3] <= 0.10:
            return [("GAME LIST", 0.99, [0.70, 0.03])]
        if st == "withdraw":
            return [
                ("GAME LIST", 0.99, [0.70, 0.03]),
                ("Are you sure you want to withdraw from this game?", 0.99, [0.50, 0.42]),
                ("CONFIRM", 0.99, [0.50, 0.52]),
                ("CANCEL", 0.99, [0.50, 0.60]),
            ]
        if st == "invite_card":
            return [
                ("GAME LIST", 0.99, [0.70, 0.03]),
                ("american bot", 0.99, [0.20, 0.22]),
                ("CREATE GAME", 0.99, [0.18, 0.78]),
                ("(#3447742) - ACCEPT INVITE", 0.99, [0.58, 0.45]),
                ("sovietunion_robot 1533", 0.99, [0.85, 0.59]),
            ]
        if st == "confirm_modal":
            return [
                ("GAME LIST", 0.99, [0.70, 0.03]),
                ("Do you want to accept the game invite?", 0.99, [0.50, 0.42]),
                ("CONFIRM", 0.99, [0.50, 0.525]),
                ("CANCEL", 0.99, [0.50, 0.600]),
            ]
        return [("PLAYER HAND", 0.99, [0.12, 0.80]), ("Setup", 0.99, [0.50, 0.06])]

    class _FakePerc:
        def detect_hand_cards(self, _f, _roi):
            return [object()] * 8

    monkeypatch.setattr(pm, "_capture_raw", _fake_capture)
    monkeypatch.setattr(pm, "_click", _fake_click)
    monkeypatch.setattr(pm, "ocr_roi", _fake_ocr)
    monkeypatch.setattr(pm.time, "sleep", lambda _s: None)

    assert pm.accept_online_invite("http://fake", _FakePerc(), opponent="sovietunion_robot", wait_timeout_s=10.0) is True
    assert [c[2] for c in clicks] == [
        "Cancel Withdraw Dialog",
        "Open Online Invite/Game Row",
        "Confirm Accept Game Invite",
    ]
    assert clicks[1][0] == 0.70 and abs(clicks[1][1] - 0.545) < 0.005


def test_steam_game_recorder_writes_valid_mp4(tmp_path, monkeypatch):
    """SteamGameRecorder must capture window frames on a background thread and save a non-empty MP4."""
    import time as _time
    from alpha_struggle.steam_bridge import video_recorder as vr

    frame = np.full((360, 640, 3), (40, 80, 120), dtype=np.uint8)
    monkeypatch.setattr(vr, "find_twilight_window", lambda: {"left": 0, "top": 0, "width": 640, "height": 360})
    monkeypatch.setattr(vr, "capture_rect_bgr", lambda _w: frame)

    out_mp4 = tmp_path / "match_test.mp4"
    rec = vr.SteamGameRecorder(out_mp4, fps=10.0, max_width=640, log_fn=lambda _m: None)
    rec.start()
    deadline = _time.time() + 2.5
    while rec.frame_count < 3 and _time.time() < deadline:
        _time.sleep(0.05)
    saved = rec.stop()
    assert saved == out_mp4
    assert out_mp4.exists() and out_mp4.stat().st_size > 0
    assert rec.frame_count >= 2


def test_ussr_ar_pass_guard_allows_genuine_zero_card_pass_without_looping():
    """Regression for Match 3 T2 AR6 timeout: USSR genuinely had 0 playable cards (Five Year Plan
    discarded the last card and China Card was face-down) while Playdek showed 'Play Your Action Round'
    + red 'Pass' button at (0.942, 0.728). Block 8D must NOT re-import in an infinite loop!"""
    from scripts.play_ussr_vs_steam_ai import _should_reimport_before_ar_pass

    sh_t2_ar6 = {"phase": "ACTION_ROUND", "decision_type": "SELECT_CARD", "turn": 2, "ar": 6}
    top_flat = "ar6ussrplayyouractionround"
    pass_btn_items = [("Pass", 0.99, [0.942, 0.728])]

    # 1. Genuine 0-card AR6 with Playdek's red 'Pass' button visible -> do NOT re-import, click Pass immediately!
    assert (
        _should_reimport_before_ar_pass(
            sh_t2_ar6, top_flat, pass_btn_items, already_reimported_key=None, has_playable_hand_card=False
        )
        is False
    )

    # 2. If 'Pass' button OCR missed (empty done_items), allow AT MOST ONE re-import for (T2, AR6), then click Pass!
    assert (
        _should_reimport_before_ar_pass(
            sh_t2_ar6, top_flat, [], already_reimported_key=None, has_playable_hand_card=False
        )
        is True
    )
    assert (
        _should_reimport_before_ar_pass(
            sh_t2_ar6, top_flat, [], already_reimported_key=(2, 6), has_playable_hand_card=False
        )
        is False
    )

    # 3. Genuine hand drift (shadow thinks 0 cards, but a playable card IS visible in hand tray) -> re-import ONCE!
    assert (
        _should_reimport_before_ar_pass(
            sh_t2_ar6, top_flat, pass_btn_items, already_reimported_key=None, has_playable_hand_card=True
        )
        is True
    )
    assert (
        _should_reimport_before_ar_pass(
            sh_t2_ar6, top_flat, pass_btn_items, already_reimported_key=(2, 6), has_playable_hand_card=True
        )
        is False
    )

    # 4. Next turn resets the per-(turn, ar) allowance.
    sh_t3_ar6 = {"phase": "ACTION_ROUND", "decision_type": "SELECT_CARD", "turn": 3, "ar": 6}
    assert (
        _should_reimport_before_ar_pass(
            sh_t3_ar6, top_flat, [], already_reimported_key=(2, 6), has_playable_hand_card=False
        )
        is True
    )


def test_ussr_missile_envy_headline_syncs_card_49_before_give(monkeypatch):
    """Regression for Match 4 T5 Headline timeout: US Headlined #49 Missile Envy* vs USSR #47 Junta
    while USSR held tied 4-Op cards (#56 Muslim Revolution & #57 ABM Treaty). Block 4B MUST commit
    US=#49 + USSR=#47 BEFORE clicking Steam so shadow lands on `USSR SELECT_CARD rcid=49` instead of
    mis-syncing #56 as US's Headline card!"""
    from scripts import play_ussr_vs_steam_ai as pvu

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 5,
            "ar": 0,
            "phase": "HEADLINE",
            "decision_player": "US",
            "vp": -9,
            "defcon": 3,
            "countries": {"25": [4, 6], "26": [3, 2], "64": [2, 0], "67": [0, 4]},
            "ussr_hand": [47, 56, 52, 57, 67, 74, 80, 77, 75],
            "us_hand": [49, 1, 2],
        }
    )

    def _fake_req(url: str, body=None, method="POST"):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(
                body["side"], int(body["card_id"]), force_from_opp=bool(body.get("force_from_opp", False))
            )
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(int(body["flat_action_id"]))}
        return {"ok": True}

    def _fake_commit(engine_url, pred, label):
        for a in bridge.legal_actions():
            if pred(a):
                return bridge.commit_action(int(a["flat_action_id"]))
        return None

    monkeypatch.setattr(pvu, "_req", _fake_req)
    monkeypatch.setattr(pvu, "_commit_legal", _fake_commit)

    synced, sh_after = pvu._sync_missile_envy_headline_before_give(
        "http://mock", bridge.summary(), pending_ussr_hl_cid=47, pending_ussr_hl_turn=5
    )
    assert synced is True
    assert sh_after["phase"] == "HEADLINE"
    assert sh_after["decision_player"] == "USSR"
    assert sh_after["decision_type"] == "SELECT_CARD"
    assert int(sh_after["resolving_card_id"]) == 49
    legal_cids = {int(a["target_card_id"]) for a in bridge.legal_actions() if a.get("target_card_id") is not None}
    assert 56 in legal_cids

    # After USSR gives #56 Muslim Revolution (USSR-associated), US gets 4 Ops (NOT USSR Muslim Revolution Event!)
    a56 = next(a for a in bridge.legal_actions() if a.get("target_card_id") == 56)
    bridge.commit_action(int(a56["flat_action_id"]))
    sh_us_ops = bridge.summary()
    assert sh_us_ops["phase"] == "HEADLINE"
    assert sh_us_ops["decision_player"] == "US"
    assert sh_us_ops["decision_type"] == "SELECT_OP_MODE"


def test_inspect_modal_ignores_background_map_labels_for_saharan_states_and_space_scoring(monkeypatch):
    """Match 4 T4 AR6 Blockade regression: exposed map labels ('Gulf States 3', 'France 3', 'South Africa 1')
    inside the wide modal OCR ROI must NEVER override the real modal target ('Saharan States' #50) or
    fabricate a country_id on space_result / scoring_result modals!"""
    from scripts import play_ussr_vs_steam_ai as pvu

    dummy = np.zeros((1080, 1920, 3), dtype=np.uint8)
    monkeypatch.setattr(pvu, "count_playdek_die_pips", lambda *_a, **_kw: 2)
    monkeypatch.setattr(pvu, "count_two_playdek_dice", lambda *_a, **_kw: None)

    # 1. Coup modal for #10 Blockade targeting Saharan States (#50), with exposed background map 'Gulf States 3' above it
    coup_items = [
        ("Gulf States 3", 0.99, [0.62, 0.43]),
        ("RESULT SUMMARY", 0.99, [0.50, 0.25]),
        ("COUP DEFENSE", 0.99, [0.50, 0.28]),
        ("Blockade", 0.99, [0.50, 0.31]),
        ("Target: Saharan States", 0.99, [0.55, 0.39]),
        ("FAILURE", 0.99, [0.55, 0.50]),
    ]
    monkeypatch.setattr(pvu, "ocr_roi", lambda *_a, **_kw: coup_items)
    kind, _lines, cid, country_id, die1, _die2 = pvu._inspect_modal(None, dummy, turn=4, roller_side="US")
    assert kind == "coup_result"
    assert cid == 10
    assert country_id == 50, f"Expected Saharan States (#50), got #{country_id}"
    assert die1 == 2

    # 2. Standalone modal country title (no 'Target:' prefix) MUST still skip 'Gulf States 3' (trailing digit!) and match 'Saharan States'
    coup_items_bare = [
        ("Gulf States 3", 0.99, [0.62, 0.43]),
        ("RESULT SUMMARY", 0.99, [0.50, 0.25]),
        ("COUP DEFENSE", 0.99, [0.50, 0.28]),
        ("Blockade", 0.99, [0.50, 0.31]),
        ("Saharan States", 0.99, [0.55, 0.39]),
    ]
    monkeypatch.setattr(pvu, "ocr_roi", lambda *_a, **_kw: coup_items_bare)
    kind2, _, cid2, country_id2, _, _ = pvu._inspect_modal(None, dummy, turn=4, roller_side="US")
    assert kind2 == "coup_result" and cid2 == 10 and country_id2 == 50

    # 3. Space Race & Scoring modals MUST return country_id=None even with exposed map labels ('France 3', 'South Africa 1')
    space_items = [
        ("France 3", 0.99, [0.39, 0.23]),
        ("SPACE RACE", 0.99, [0.50, 0.26]),
        ("RESULT SUMMARY", 0.99, [0.50, 0.29]),
        ("Decolonization", 0.99, [0.50, 0.33]),
        ("FAILURE", 0.99, [0.50, 0.45]),
    ]
    monkeypatch.setattr(pvu, "ocr_roi", lambda *_a, **_kw: space_items)
    k_sp, _, cid_sp, country_sp, _, _ = pvu._inspect_modal(None, dummy, turn=2, roller_side="US")
    assert k_sp == "space_result" and cid_sp == 30 and country_sp is None

    scoring_items = [
        ("South Africa 1", 0.99, [0.49, 0.72]),
        ("SCORING REGION", 0.99, [0.50, 0.24]),
        ("SOUTH AMERICA SCORING", 0.99, [0.50, 0.28]),
        ("TOTAL POINTS", 0.99, [0.50, 0.34]),
    ]
    monkeypatch.setattr(pvu, "ocr_roi", lambda *_a, **_kw: scoring_items)
    k_sc, _, cid_sc, country_sc, _, _ = pvu._inspect_modal(None, dummy, turn=4, roller_side="US")
    assert k_sc == "scoring_result" and cid_sc == 81 and country_sc is None


def test_us_missile_envy_headline_pre_injects_stolen_card_and_post_event_board_aligns(monkeypatch):
    """Match 4 US-side alignment regressions:
    1. When US headlined #49 Missile Envy and floating dock reveals #56 Muslim Revolution,
       _align_shadow_to_us_event MUST pre-inject #56 into USSR's shadow hand BEFORE committing USSR's Headline #47!
    2. After USSR's event substeps (e.g. Suez Crisis #28), _align_shadow_to_us_event MUST sync the live board
       BEFORE handing back to US post-event Ops!"""
    from scripts import play_vs_steam_ai as pvs

    dummy = np.zeros((1280, 2048, 3), dtype=np.uint8)

    # --- Part 1: Missile Envy stolen card pre-injection ---
    calls_1: list[tuple[str, dict | None]] = []
    sh_state = {
        "phase": "HEADLINE",
        "decision_player": "USSR",
        "decision_type": "SELECT_CARD",
        "turn": 5,
        "ar": 0,
        "us_hand": [{"id": 19}],
        "countries": {str(i): [1, 0] for i in range(10)},
        "history": [{"side": "US", "action_name": "SelectCard #49 (Missile Envy)"}],
    }

    def _fake_req_1(url: str, body=None, method="POST"):
        calls_1.append((url.rsplit("/", 1)[-1], body))
        if url.endswith("/summary"):
            return dict(sh_state)
        if url.endswith("/ensure_card_in_hand"):
            return {"ok": True}
        return {"ok": True}

    def _fake_commit_1(_u, _pred, lbl):
        calls_1.append(("commit_legal", {"label": lbl}))
        sh_state["decision_player"] = "US"
        sh_state["decision_type"] = "SELECT_OP_MODE"
        return {"action_name": lbl}

    monkeypatch.setattr(pvs, "_req", _fake_req_1)
    monkeypatch.setattr(pvs, "_commit_legal", _fake_commit_1)
    monkeypatch.setattr(pvs, "has_center_card_preview", lambda _f: True)
    monkeypatch.setattr(pvs, "has_modal_confirm_circle", lambda _f: False)
    monkeypatch.setattr(pvs, "_has_colored_continue_btn", lambda _f: False)
    monkeypatch.setattr(pvs, "read_floating_event_card", lambda _p, _f: (56, "Muslim Revolution", 0.99))

    ok1 = pvs._align_shadow_to_us_event(
        "http://hud", "http://eng", None, dummy, {}, {"turn": 5, "ar": 0}, dict(sh_state), ev_cid_hint=47
    )
    assert ok1 is True
    idx_56 = next(i for i, (ep, b) in enumerate(calls_1) if ep == "ensure_card_in_hand" and (b or {}).get("card_id") == 56)
    idx_hl47 = next(i for i, (ep, b) in enumerate(calls_1) if ep == "commit_legal" and "#47" in str((b or {}).get("label")))
    assert idx_56 < idx_hl47, "Stolen card #56 must be injected into USSR hand BEFORE committing USSR Headline #47!"

    # --- Part 2: Post-USSR-Event (Suez Crisis #28) board alignment before US post-event Ops ---
    calls_2: list[tuple[str, dict | None]] = []
    sh_suez = {
        "phase": "ACTION_ROUND",
        "decision_player": "USSR",
        "decision_type": "POINT_NODE",
        "turn": 2,
        "ar": 4,
        "defcon": 2,
        "us_hand": [{"id": 15}],
        "countries": {str(i): [2, 0] for i in range(10)},
        "history": [{"side": "US", "action_name": "SelectCard #28 (Suez Crisis)"}],
    }
    live_after_suez = {i: (2, 0) for i in range(10)}
    live_after_suez[1] = (0, 0)  # USSR removed UK x2 (not Israel!)

    def _fake_req_2(url: str, body=None, method="POST"):
        calls_2.append((url.rsplit("/", 1)[-1], body))
        if url.endswith("/summary"):
            return dict(sh_suez)
        return {"ok": True}

    def _fake_finish(_u):
        sh_suez["decision_player"] = "US"
        sh_suez["decision_type"] = "SELECT_OP_MODE"
        sh_suez["pending_op_card_id"] = 28
        sh_suez["countries"]["1"] = [1, 0]  # simulated wrong model guess (1 UK instead of 2 UK)

    monkeypatch.setattr(pvs, "_req", _fake_req_2)
    monkeypatch.setattr(pvs, "_finish_current_ussr_card_substeps", _fake_finish)
    monkeypatch.setattr(pvs, "has_center_card_preview", lambda _f: False)
    monkeypatch.setattr(pvs, "has_modal_confirm_circle", lambda _f: False)
    monkeypatch.setattr(pvs, "_has_colored_continue_btn", lambda _f: True)  # skip step 1 so we isolate step 3 post-event sync!
    monkeypatch.setattr(pvs, "detect_defcon_from_top_bar", lambda _f: 2)
    monkeypatch.setattr(pvs, "read_board_countries_from_frame", lambda *_a, **_kw: dict(live_after_suez))
    monkeypatch.setattr(
        pvs,
        "read_china_card_and_hand_counts",
        lambda *_a, **_kw: {"china_card_holder": "USSR", "china_card_playable": True},
    )

    ok2 = pvs._align_shadow_to_us_event(
        "http://hud", "http://eng", None, dummy, {}, {"turn": 2, "ar": 4, "active_side": "US"}, dict(sh_suez)
    )
    assert ok2 is True
    sync_calls = [b for ep, b in calls_2 if ep == "sync_board_countries"]
    assert len(sync_calls) == 1
    assert sync_calls[0]["countries"]["1"] == [0, 0]


def test_match_country_name_rejects_ambiguous_states_and_matches_saharan_states(monkeypatch):
    """Regression for Match 4 T4 AR6: wrapped 'Saharan' + 'States' on Blockade Coup modal must NEVER
    fuzzy-match bare 'States' -> #27 Gulf States; instead match #50 Saharan States!"""
    from scripts.play_vs_steam_ai import match_country_name
    from scripts import play_ussr_vs_steam_ai as pvu

    assert match_country_name("States") is None
    assert match_country_name("African States") is None
    assert match_country_name("Saharan") == 50
    assert match_country_name("Saharan States") == 50
    assert match_country_name("Gulf States") == 27

    dummy_frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    monkeypatch.setattr(
        pvu,
        "ocr_roi",
        lambda _p, _f, _roi: [
            ("MILITARY COUP", 0.99, [0.50, 0.20]),
            ("Target Summary:", 0.99, [0.35, 0.26]),
            ("Blockade*", 0.99, [0.35, 0.30]),
            ("Saharan", 0.99, [0.50, 0.40]),
            ("States", 0.99, [0.50, 0.44]),
            ("Result Summary:", 0.99, [0.65, 0.26]),
            ("NO CHANGE", 0.99, [0.65, 0.60]),
        ],
    )
    monkeypatch.setattr(pvu, "count_playdek_die_pips", lambda _f, **_kw: 2)
    kind, _lines, cid, country_id, die1, _die2 = pvu._inspect_modal(object(), dummy_frame, turn=4, roller_side="US")
    assert kind == "coup_result"
    assert cid == 10
    assert country_id == 50
    assert die1 == 2


def test_online_player_ratings_screen_classified_as_game_over_and_clicks_end_game(monkeypatch):
    """Regression for Match 4 post-game screen: Playdek Online displays a second 'PLAYER RATINGS'
    modal ('Previous Rating:', 'New Rating:', 'END GAME', 'REMATCH') with the board/hand still visible
    behind it. classify_playdek_screen MUST return 'game_over' and accept_online_invite MUST click 'END GAME'."""
    from alpha_struggle.steam_bridge import playdek_menu as pm

    ratings_lines = [
        "americanbot",
        "USSR",
        "Headline",
        "00:00:00",
        "PLAYER",
        "RATINGS",
        "Previous Rating:",
        "Change:",
        "New Rating:",
        "END GAME",
        "REMATCH",
        "PLAYERHAND",
        "DISCARD",
        "REMOVED",
    ]
    assert pm.classify_playdek_screen(ratings_lines) == "game_over"

    dummy = np.zeros((1280, 2048, 3), dtype=np.uint8)
    clicks: list[tuple[float, float, str]] = []
    stages = iter(["ratings", "in_game"])
    cur = {"stage": "ratings"}

    monkeypatch.setattr(pm, "_capture_raw", lambda _u: cur.update(stage=next(stages, "in_game")) or dummy)
    monkeypatch.setattr(pm, "_click", lambda _u, nx, ny, lbl: clicks.append((nx, ny, lbl)) or {"ok": True})
    monkeypatch.setattr(pm.time, "sleep", lambda _s: None)

    def _fake_ocr(_p, _f, roi):
        if cur["stage"] == "ratings":
            return [
                ("PLAYER RATINGS", 0.99, [0.50, 0.25]),
                ("Previous Rating:", 0.99, [0.35, 0.40]),
                ("New Rating:", 0.99, [0.35, 0.50]),
                ("END GAME", 0.99, [0.38, 0.65]),
                ("REMATCH", 0.99, [0.62, 0.65]),
                ("PLAYERHAND", 0.99, [0.12, 0.80]),
            ]
        return [("PLAYER HAND", 0.99, [0.12, 0.80]), ("Setup", 0.99, [0.50, 0.06])]

    class _FakePerc:
        def detect_hand_cards(self, _f, _roi):
            return [object()] * 8

    monkeypatch.setattr(pm, "ocr_roi", _fake_ocr)
    assert pm.accept_online_invite("http://fake", _FakePerc(), opponent="sovietunion_robot", wait_timeout_s=10.0) is True
    assert len(clicks) == 1
    assert clicks[0][0] == 0.38 and clicks[0][1] == 0.65 and clicks[0][2] == "Dismiss Online Game Over"


def test_sync_ussr_missile_envy_ar_event_grants_3_ops_and_locks_us_to_card_49(monkeypatch):
    """Match 5 T4 AR1 regression: USSR plays #49 Missile Envy as Event -> steals US #44 Bear Trap (3 Ops)
    -> places 3 Influence -> US MUST be locked to playing #49 Missile Envy on US T4 AR1!"""
    from scripts import play_vs_steam_ai as pvs

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 4,
            "ar": 1,
            "phase": "ACTION_ROUND",
            "decision_player": "USSR",
            "vp": -7,
            "defcon": 2,
            "us_hand": [18, 22, 30, 37, 44, 68, 69, 79],
            "ussr_hand": [49, 1, 2, 3],
            "preserve_existing": False,
        }
    )
    bridge.sync_board_countries({"81": [0, 2], "79": [1, 2], "64": [0, 2]})

    def _fake_req(url: str, body=None, method="POST"):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(body["side"], int(body["card_id"]))
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(int(body["flat_action_id"]))}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req)
    gl = [
        "Turn4,USSRAR1",
        "MissileEnvy",
        "Event:MissileEnvy",
        "USrevealsBearTrap*",
        "Place Influence (3 Ops):",
        "USSR +1 in Chile [0][3]",
        "USSR +1 in Brazil [1][3]",
        "USSR+1 inMexico[0][3]",
    ]
    assert pvs._sync_ussr_from_gamelog_lines("http://mock", gl, bridge.summary()) is True
    sh = bridge.summary()
    assert sh["decision_player"] == "US"
    assert sh["decision_type"] == "SELECT_CARD"
    # US MUST have received #49 Missile Envy and be forced to play ONLY #49 on T4 AR1!
    legal_cids = [int(a["target_card_id"]) for a in bridge.legal_actions() if a.get("target_card_id") is not None]
    assert legal_cids == [49], f"Expected US locked to [#49 Missile Envy], got {legal_cids}"
    assert sh["countries"].get("81") == [0, 3]
    assert sh["countries"].get("79") == [1, 3]
    assert sh["countries"].get("64") == [0, 3]


def test_detect_revealed_headline_pair_handles_maynotbehelo_scoring_ocr(monkeypatch):
    """Regression for Match 5 T7 Headline SALT Negotiations hang: top-left US Headline card
    '#38 Southeast Asia Scoring*' OCR'd its red header as 'MAYNOTBEHELO' (D->O) + 'SOUTHEAST' / 'ASLA' / 'ORING*'.
    _detect_revealed_headline_pair MUST strip noisy MAY NOT BE HELD variants and return (38, 43)!"""
    from scripts import play_ussr_vs_steam_ai as pvu

    dummy = np.zeros((900, 1600, 3), dtype=np.uint8)

    def _fake_ocr(_p, _f, roi):
        if roi[0] < 0.15 and roi[1] < 0.10:
            return [
                ("MAYNOTBEHELO", 0.955, [0.1416, 0.0583]),
                ("SOUTHEAST", 0.9978, [0.1413, 0.0833]),
                ("ASLA", 0.7996, [0.1412, 0.1000]),
                ("ORING*", 0.9873, [0.1469, 0.1178]),
            ]
        if roi[0] >= 0.60 and roi[1] >= 0.60:
            return [("SALT NEGOTIATIONS*", 0.99, [0.715, 0.74])]
        return []

    monkeypatch.setattr(pvu, "ocr_roi", _fake_ocr)
    us_cid, ussr_cid = pvu._detect_revealed_headline_pair(object(), dummy, turn=7, known_ussr_cid=43)
    assert (us_cid, ussr_cid) == (38, 43)


def test_read_board_preserves_valid_cam_dy_on_tie_and_pan_drags_empty_ocean(monkeypatch):
    """Match 5 regressions:
    1. read_board_countries_from_frame MUST NOT discard a valid cam_dy (e.g. +0.0113) when unshifted
       dy=0.0 ties on raw tile presence count (previously sliced off the bottom of red '4' -> '2' on Thailand!).
    2. _pan_map_for_country and _restore_map_pan MUST drag strictly in empty open ocean (x=0.08 / 0.65),
       NEVER over Brazil (0.30, 0.66) or Morocco/W. African States (0.34)!"""
    from scripts import import_steam_state as iss
    from scripts import play_vs_steam_ai as pvs

    dummy = np.zeros((1280, 2048, 3), dtype=np.uint8)
    monkeypatch.setattr(iss, "detect_camera_offset", lambda _f: (0.0, 0.0113))
    monkeypatch.setattr(
        iss,
        "_count_detected_tiles",
        lambda _f, _c, dy, dx=0.0, max_base_ny=0.77: (38, 96.0) if abs(dy - 0.0113) < 1e-4 else (38, 94.0),
    )
    y_frame = np.zeros((1280, 2048, 3), dtype=np.uint8)
    for row in range(1280):
        y_frame[row, :, 0] = row % 256
        y_frame[row, :, 1] = row // 256
    crop_top_rows: list[int] = []

    def _spy_row(patch, side):
        if side == "US" and patch.size > 0:
            crop_top_rows.append(int(patch[0, 0, 1]) * 256 + int(patch[0, 0, 0]))
        return (False, False)

    monkeypatch.setattr(iss, "_detect_influence_tile", _spy_row)
    iss.read_board_countries_from_frame(None, y_frame, {"36": [0.783, 0.483]})
    # At ny=0.483 + cam_dy=0.0113 = 0.4943 -> py=633, dy_top=6 -> top row=627 (vs 612 if dy were reset to 0.0!)
    assert crop_top_rows and abs(crop_top_rows[0] - 627) <= 2, f"Expected shifted row ~627, got {crop_top_rows}"

    drags: list[tuple[float, float, float, float]] = []
    monkeypatch.setattr(
        pvs,
        "_drag_norm",
        lambda _u, x0, y0, x1, y1, **_kw: drags.append((x0, y0, x1, y1)) or True,
    )
    monkeypatch.setattr(pvs, "_capture_raw", lambda _u: dummy)
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)
    dy_seq = iter([-0.085, -0.085, 0.0])
    monkeypatch.setattr(pvs, "detect_camera_dy", lambda _f: next(dy_seq, 0.0))

    new_dy, pdir = pvs._pan_map_for_country("http://hud", 0.808, 0.0)
    assert pdir == "up" and abs(new_dy - (-0.085)) < 1e-4
    assert pvs._restore_map_pan("http://hud", "up") is True
    assert len(drags) >= 2
    for x0, y0, x1, y1 in drags:
        assert x0 in (0.08, 0.65) and x1 in (0.08, 0.65), f"Drag must stay in empty ocean (0.08/0.65), got ({x0},{y0})->({x1},{y1})"
        assert 0.45 <= y0 <= 0.73 and 0.45 <= y1 <= 0.73


def test_ussr_sync_us_un_intervention_pre_injects_paired_card_and_ignores_ussr_lines(monkeypatch):
    """Match 5 T6 AR6 & T1 AR1 regressions:
    1. When US plays #32 UN Intervention + #50 We Will Bury You (4 Ops -> US+3 in Thailand) while US's
       hidden shadow hand holds NO USSR-event cards, _sync_us_from_gamelog_lines MUST pre-inject #50
       BEFORE committing Mode=event so `play_mode_event` is legal and Thailand gets +3!
    2. When US post-event Ops falls back to `OPS_INFLUENCE` after Warsaw Pact, `USSR+2inYugoslavia`
       lines MUST NEVER be synced as US placements!"""
    from scripts import play_ussr_vs_steam_ai as pvu

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 6,
            "ar": 6,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": -13,
            "defcon": 2,
            # US hidden hand deliberately holds ONLY US/Neutral cards (NO USSR-event card!)
            "us_hand": [32, 5, 18, 22],
            "ussr_hand": [55, 1, 2, 3],
            "preserve_existing": False,
        }
    )
    bridge.sync_board_countries({"36": [2, 4]})  # Thailand [2, 4] (USSR controlled -> 1st click=2 Ops, 2nd=1, 3rd=1 = 4 Ops!)

    def _fake_req(url: str, body=None, method="POST"):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(
                body["side"], int(body["card_id"]), force_from_opp=bool(body.get("force_from_opp", False))
            )
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(int(body["flat_action_id"]))}
        return {"ok": True}

    def _fake_commit(_u, pred, _lbl):
        for a in bridge.legal_actions():
            if pred(a):
                return bridge.commit_action(int(a["flat_action_id"]))
        return None

    monkeypatch.setattr(pvu, "_req", _fake_req)
    monkeypatch.setattr(pvu, "_commit_legal", _fake_commit)

    gl = [
        "UNIntervention",
        "Event:UNIntervention",
        'USplays"WeWill BuryYou"*',
        "PlaceInfluence(4Ops):",
        "US+3inThailand[5][4]",
    ]
    assert pvu._sync_us_from_gamelog_lines("http://mock", gl, bridge.summary()) is True
    sh = bridge.summary()
    assert sh["decision_player"] == "USSR"
    assert sh["countries"].get("36") == [5, 4], f"Expected Thailand=[5, 4] after 4-Op UN Intervention + #50, got {sh['countries'].get('36')}"


def test_ussr_south_african_unrest_waits_for_dialog_and_selects_stage1_branch(monkeypatch):
    """Regression for Match 6 T4 Headline #53 South African Unrest hang:
    1. While preceding US Headline (#80 One Small Step) is still animating and the Choose Effect modal
       hasn't appeared yet, Stage 0 MUST return 'wait' (never click map countries into empty air!).
    2. Once the modal appears, Stage 0 (#63 South Africa) is committed in shadow and Stage 1's proposal
       decides whether to click 'Add Influence Adjacent to South Africa' (#59/#62) or 'Gain 2 Influence
       in South Africa' (#63)!"""
    from scripts import play_ussr_vs_steam_ai as pvu

    dummy = np.zeros((900, 1600, 3), dtype=np.uint8)
    sa_modal_items = [
        ("SSOUTH", 0.89, [0.334, 0.186]),
        ("AFRICAN", 0.96, [0.489, 0.186]),
        ("UNRESTS", 0.89, [0.655, 0.186]),
        ("ChooseEffect:", 0.98, [0.501, 0.239]),
        ("OPTIONS", 0.99, [0.615, 0.287]),
        ("Gain2 InfluenceinSouth", 0.96, [0.615, 0.402]),
        ("Add Influence Adjacent", 0.96, [0.616, 0.533]),
    ]

    def _run_case(stage1_target_cid: int, modal_open: bool):
        bridge = _make_test_bridge()
        bridge.import_board_state(
            {
                "turn": 4,
                "ar": 0,
                "phase": "HEADLINE",
                "decision_player": "US",
                "vp": -10,
                "defcon": 3,
                "countries": {"63": [3, 0], "59": [0, 1], "62": [0, 0]},
                "us_hand": [80, 1, 2],
                "ussr_hand": [53, 4, 8],
                "preserve_existing": False,
            }
        )
        bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("target_card_id") == 80)["flat_action_id"])
        bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("target_card_id") == 53)["flat_action_id"])
        prop0 = next(a for a in bridge.legal_actions() if a.get("target_country_id") == 63)
        clicks: list[tuple[float, float, str]] = []

        def _fake_req(url: str, body=None, method="POST"):
            if url.endswith("/api/click_norm"):
                clicks.append((body["nx"], body["ny"], body["label"]))
                return {"ok": True}
            if url.endswith("/commit_action"):
                return {"record": bridge.commit_action(int(body["flat_action_id"]))}
            if url.endswith("/propose_action"):
                act = next(a for a in bridge.legal_actions() if a.get("target_country_id") == stage1_target_cid)
                return {"proposal": act}
            return {"ok": True}

        monkeypatch.setattr(pvu, "_req", _fake_req)
        monkeypatch.setattr(pvu, "ocr_roi", lambda *_a, **_kw: sa_modal_items if modal_open else [("Headline", 0.99, [0.5, 0.08])])
        res = pvu._resolve_south_african_unrest_dialog("http://hud", "http://eng", object(), dummy, prop0)
        return res, clicks, bridge.summary()

    # Case 1: Dialog not open yet -> wait cleanly without committing Stage 0 or clicking!
    res_w, clicks_w, sh_w = _run_case(stage1_target_cid=59, modal_open=False)
    assert res_w == "wait" and clicks_w == []
    assert int(sh_w["resolving_card_id"]) == 53 and int(sh_w["event_stage"]) == 0

    # Case 2: Modal open + model wants Angola (#59) -> click 'Add Influence Adjacent', leave shadow on stage 1!
    res_adj, clicks_adj, sh_adj = _run_case(stage1_target_cid=59, modal_open=True)
    assert res_adj == "clicked_adjacent"
    assert len(clicks_adj) == 1 and "Adjacent" in clicks_adj[0][2]
    assert int(sh_adj["resolving_card_id"]) == 53 and int(sh_adj["event_stage"]) == 1

    # Case 3: Modal open + model wants +2 South Africa (#63) -> click 'Gain 2 Influence', finish #53 -> AR1!
    res_p2, clicks_p2, sh_p2 = _run_case(stage1_target_cid=63, modal_open=True)
    assert res_p2 == "clicked_plus2"
    assert len(clicks_p2) == 1 and "Gain2" in clicks_p2[0][2]
    assert sh_p2["phase"] == "ACTION_ROUND" and int(sh_p2["ar"]) == 1


def test_match_right_button_tolerates_place_lnfluence_and_conduct_operations():
    """Regression for Match 7 T5 AR3 (#71 Nixon Plays the China Card floating Ops hang):
    RapidOCR often reads 'Place Influence' as 'Place lnfluence' (I->l) and floating Ops menus
    can show 'Conduct Operations'. Both _right_menu_ocr_ready and _match_right_button MUST match!"""
    from scripts.auto_play_steam import _match_right_button
    from scripts.play_vs_steam_ai import _right_menu_ocr_ready

    items_lnf = [
        ("Place lnfluence", 0.94, [0.879, 0.356]),
        ("Realignment Rolls", 0.98, [0.879, 0.421]),
        ("Coup Attempt", 0.99, [0.879, 0.487]),
    ]
    assert _right_menu_ocr_ready(items_lnf) is True
    hit1 = _match_right_button(items_lnf, "op_mode_influence")
    assert hit1 is not None and hit1[0] == "Place lnfluence"
    hit2 = _match_right_button(items_lnf, "play_mode_ops_influence")
    assert hit2 is not None and hit2[0] == "Place lnfluence"

    items_ops = [("Conduct Operations", 0.97, [0.879, 0.356])]
    assert _right_menu_ocr_ready(items_ops) is True
    hit3 = _match_right_button(items_ops, "op_mode_influence")
    assert hit3 is not None and hit3[0] == "Conduct Operations"


def test_coup_modal_never_matches_north_korea_as_korean_war_and_realign_gamelog_parses_fullwidth_rolls(monkeypatch):
    """Regressions for Match 7 T1 AR4 & T4 AR1:
    1. Coup modal targeting 'North Korea' (#43) without a card title must NOT fuzzy-match #11 Korean War!
    2. Game Log multi-roll Realignment with full-width Chinese parens ('USrolls5（+1)=6') must commit
       all exact (us_die, ussr_die) pairs cleanly!"""
    from scripts import play_ussr_vs_steam_ai as pvu

    dummy = np.zeros((900, 1600, 3), dtype=np.uint8)
    monkeypatch.setattr(pvu, "count_playdek_die_pips", lambda *_a, **_kw: 6)
    monkeypatch.setattr(
        pvu,
        "ocr_roi",
        lambda *_a, **_kw: [
            ("MILITARY COUP", 0.99, [0.50, 0.20]),
            ("Target Summary:", 0.99, [0.35, 0.26]),
            ("North Korea", 0.99, [0.35, 0.38]),
            ("Result Summary:", 0.99, [0.65, 0.26]),
            ("SUCCESS", 0.99, [0.65, 0.55]),
        ],
    )
    kind, _lines, cid, country_id, die1, _die2 = pvu._inspect_modal(object(), dummy, turn=1, roller_side="US")
    assert kind == "coup_result"
    assert country_id == 43
    assert cid is None, f"Target country 'North Korea' must NOT match card #{cid}!"
    assert die1 == 6

    # Part 2: Game Log multi-roll Realignment with full-width '（' parens
    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 4,
            "ar": 1,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": 6,
            "defcon": 2,
            "us_hand": [49, 1, 2],
            "ussr_hand": [108, 4],
            "preserve_existing": False,
        }
    )
    bridge.sync_board_countries({"79": [1, 3]})  # Brazil
    committed_rolls: list[tuple[int, int]] = []

    def _fake_req(url: str, body=None, method="POST"):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(
                body["side"], int(body["card_id"]), force_from_opp=bool(body.get("force_from_opp", False))
            )
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(int(body["flat_action_id"]))}
        if url.endswith("/commit_die_roll"):
            committed_rolls.append((int(body["roller_die"]), int(body.get("opp_die", 0))))
            return {"record": bridge.commit_die_roll(int(body["roller_die"]), int(body.get("opp_die", 0)))}
        if url.endswith("/sync_board_countries"):
            return bridge.sync_board_countries(body.get("countries", {}))
        return {"ok": True}

    def _fake_commit(_u, pred, _lbl):
        for a in bridge.legal_actions():
            if pred(a):
                return bridge.commit_action(int(a["flat_action_id"]))
        return None

    monkeypatch.setattr(pvu, "_req", _fake_req)
    monkeypatch.setattr(pvu, "_commit_legal", _fake_commit)
    gl = [
        "MissileEnvy",
        "Realignment(2Ops):",
        "Target:Brazil",
        "USSRrolls6(+1)=7",
        "USrolls5（+1)=6",
        "Target:Brazil",
        "USSRrolls1（+1)=2",
        "USrolls2（+1)=3",
        "USSR-1inBrazil[1][2]",
    ]
    assert pvu._sync_us_from_gamelog_lines("http://mock", gl, bridge.summary()) is True
    assert committed_rolls == [(5, 6), (2, 1)], f"Expected [(5, 6), (2, 1)], got {committed_rolls}"


def test_read_us_gamelog_always_clicks_header_close_and_blockade_no_discard_passes(monkeypatch):
    """Regressions for Match 8 T1 Headline & T6 Headline -> T6 AR1:
    1. _read_us_gamelog_for_ar MUST unconditionally click the opened popup header (close_x, top_y)
       even when dense scrolled white text hides the popup from find_open_gamelog_popup_spans,
       so it NEVER stays open covering #49 Missile Envy in USSR's hand tray!
    2. Blockade (#10) Headline with no 'USdiscards' line must commit CONFIRM_DONE / PASS instead
       of refusing card=#10!"""
    from scripts import play_ussr_vs_steam_ai as pvu

    dummy = np.zeros((900, 1600, 3), dtype=np.uint8)
    clicks: list[tuple[float, float, str]] = []

    def _fake_req_gl(url: str, body=None, method="POST"):
        if url.endswith("/api/click_norm"):
            clicks.append((body["nx"], body["ny"], body["label"]))
        return {"ok": True}

    monkeypatch.setattr(pvu, "_req", _fake_req_gl)
    monkeypatch.setattr(pvu, "_capture_raw", lambda _u: dummy)
    monkeypatch.setattr(pvu, "_drag_norm", lambda *_a, **_kw: True)
    monkeypatch.setattr(pvu, "_find_opened_gamelog_popup_xspan", lambda _f, _tx: (0.58, 0.75))
    monkeypatch.setattr(pvu, "_find_gamelog_popup_top_y", lambda _f, _x0, _x1: 0.712)
    monkeypatch.setattr(pvu, "_ensure_gamelog_popups_closed", lambda *_a, **_kw: dummy)
    monkeypatch.setattr(pvu.time, "sleep", lambda _s: None)

    def _fake_ocr(_p, _f, roi):
        if roi[1] >= 0.90:
            return [("Turn 6, Headline", 0.99, [0.66, 0.972])]
        return ["ColonialRearGuards&MissileEnvy", "Event:MissileEnvy", "Event:ColonialRearGuards"]

    monkeypatch.setattr(pvu, "ocr_roi", lambda p, f, roi: [(t, 0.99, [0.66, 0.80]) for t in _fake_ocr(p, f, roi)] if roi[1] < 0.90 else _fake_ocr(p, f, roi))
    lines_out = pvu._read_latest_us_gamelog("http://hud", object(), dummy, turn=6, ar=0, retries=1)
    assert lines_out
    assert any(lbl == "Close US Game Log Popup" for _, _, lbl in clicks), f"Expected unconditional header close click, got {clicks}"

    # Part 2: Blockade (#10) with no discard commits CONFIRM_DONE / PASS
    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 1,
            "ar": 0,
            "phase": "HEADLINE",
            "decision_player": "US",
            "vp": 0,
            "defcon": 5,
            "countries": {"7": [4, 0], "18": [0, 1]},
            "us_hand": [10, 1, 2],  # Only 0-Op cards -> must decline Blockade discard (PASS)
            "ussr_hand": [19, 4, 8],
            "preserve_existing": False,
        }
    )
    bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("target_card_id") == 10)["flat_action_id"])
    bridge.commit_action(next(a for a in bridge.legal_actions() if a.get("target_card_id") == 19)["flat_action_id"])
    sh_b = bridge.summary()
    if sh_b["decision_player"] == "US" and sh_b["decision_type"] == "SELECT_CARD" and int(sh_b["resolving_card_id"]) == 10:
        def _fake_req_b(url: str, body=None, method="POST"):
            if url.endswith("/summary"):
                return bridge.summary()
            if url.endswith("/legal_actions"):
                return {"actions": bridge.legal_actions()}
            if url.endswith("/ensure_card_in_hand"):
                return bridge.ensure_card_in_hand(body["side"], int(body["card_id"]))
            if url.endswith("/commit_action"):
                return {"record": bridge.commit_action(int(body["flat_action_id"]))}
            if url.endswith("/sync_board_countries"):
                return bridge.sync_board_countries(body.get("countries", {}))
            return {"ok": True}

        def _fake_commit_b(_u, pred, _lbl):
            for a in bridge.legal_actions():
                if pred(a):
                    return bridge.commit_action(int(a["flat_action_id"]))
            return None

        monkeypatch.setattr(pvu, "_req", _fake_req_b)
        monkeypatch.setattr(pvu, "_commit_legal", _fake_commit_b)
        gl_blk = [
            "TrumanDoctrine*&Blockade*",
            "USSRHeadlinesTrumanDoctrine*",
            "USHeadlinesBlockade*",
            "Event:Blockade*",
            "Event:TrumanDoctrine*",
            "USSR-1inYugoslavia[0][0]",
        ]
        assert pvu._sync_us_from_gamelog_lines("http://mock", gl_blk, bridge.summary()) is True
        sh_after = bridge.summary()
        assert sh_after["phase"] == "ACTION_ROUND" and sh_after["decision_player"] == "USSR"





def test_classify_us_die_panel_blocks_premature_preview_and_accepts_result_summary():
    """Match 6 regression (T1 AR2 Malaysia, T1 AR3 Egypt, T3 AR1 Iran):
    Result Preview / bare map OCR must NEVER be classified as 'result', so OpenCV die-pip
    detection cannot prematurely commit a fake die=1 before Roll is clicked."""
    from scripts.play_vs_steam_ai import _classify_us_die_panel

    # Preview modals (before clicking Roll)
    assert _classify_us_die_panel(["Result Preview", "Malaysia", "Operations Summary", "Coup Defense"]) == "preview"
    assert _classify_us_die_panel(["Operations Summary", "Egypt", "2 Ops"]) == "preview"
    assert _classify_us_die_panel(["Iran"], top_txt="Roll Die for Coup Attempt") == "preview"
    assert _classify_us_die_panel(["Realignment Preview", "Thailand"]) == "preview"

    # Bare map / modal still fading in -> unknown (never commits a die!)
    assert _classify_us_die_panel(["Thailand", "Burma", "India"]) == "unknown"
    assert _classify_us_die_panel([]) == "unknown"

    # Result Summary modals (after clicking Roll) -> result
    assert _classify_us_die_panel(["Result Summary", "Malaysia", "Success"]) == "result"
    assert _classify_us_die_panel(["Result Summary", "Egypt", "Failed"], top_txt="Roll Die") == "result"
    assert _classify_us_die_panel(["Korean War", "Victory"]) == "result"
    assert _classify_us_die_panel(["Korean War", "Defeat"]) == "result"
    assert _classify_us_die_panel(["Realignment", "No Change"]) == "result"
    assert _classify_us_die_panel(["Quagmire", "Escaped"]) == "result"


def test_is_own_just_played_card_modal_handles_multistep_resolve_event_first():
    """Match 6 T1 AR2->AR3 regression: US played #11 Korean War with ResolveEventFirst (6 history
    entries: SelectCard #11 -> EVENT -> Roll WAR_EVENT -> OpMode COUP -> PointNode #38 -> Roll COUP).
    Previously history[-5:] missed SelectCard #11, causing US's own #11 coup_result modal to be
    misattributed as USSR's T1 AR3 play instead of dismissed!"""
    from scripts.play_vs_steam_ai import _is_own_just_played_card_modal

    shadow_after_kw = {
        "waiting_for_die": None,
        "decision_type": "SELECT_CARD",
        "decision_player": "USSR",
        "history": [
            {"side": "USSR", "action_name": "SelectCard #9 (Vietnam Revolts)"},
            {"side": "US", "action_name": "SelectCard #11 (Korean War)"},
            {"side": "US", "action_name": "Resolution: EVENT"},
            {"side": "USSR", "action_name": "Roll WAR_EVENT: 6"},
            {"side": "US", "action_name": "Resolution: OPS_COUP / OpMode: COUP"},
            {"side": "US", "action_name": "PointNode #38 (Malaysia)"},
            {"side": "US", "action_name": "Roll COUP: 1"},
        ],
    }
    # Own lingering #11 coup_result modal -> MUST be detected and dismissed!
    assert _is_own_just_played_card_modal(shadow_after_kw, "coup_result", 11) == (True, 11)
    # Opponent's real T1 AR3 card (#105 Special Relationship) -> MUST NOT be dismissed!
    assert _is_own_just_played_card_modal(shadow_after_kw, "coup_result", 105) == (False, 11)

    # Active opponent event resolution (decision_type != SELECT_CARD, e.g. Lone Gunman #62 / Che #107) -> NEVER dismiss!
    shadow_active_event = dict(shadow_after_kw, decision_type="OP_MODE")
    assert _is_own_just_played_card_modal(shadow_active_event, "coup_result", 11) == (False, None)

    # When USSR was the last SelectCard #, never treat as US's own modal
    shadow_after_ussr = {
        "waiting_for_die": None,
        "decision_type": "SELECT_CARD",
        "decision_player": "USSR",
        "history": [
            {"side": "US", "action_name": "SelectCard #11 (Korean War)"},
            {"side": "USSR", "action_name": "SelectCard #105 (Special Relationship)"},
        ],
    }
    assert _is_own_just_played_card_modal(shadow_after_ussr, "coup_result", 105) == (False, 105)


def test_detect_camera_offset_tracks_2d_horizontal_and_vertical_pan():
    """Match 7 T2 AR3 regression: Playdek auto-panned horizontally by dx=-0.026, dy=+0.008 on
    USSR Formosan Resolution*. detect_camera_offset MUST measure BOTH dx and dy accurately on
    16:10 (Mac) and 4:3 (Windows) so neither board alignment nor country clicks miss by 25px!"""
    from alpha_struggle.steam_bridge.playdek_ui import _scale_center_x, detect_camera_offset

    def _make_ocean_with_eu_banner(w: int, h: int, dx: float, dy: float) -> np.ndarray:
        # Pale ocean canvas (low saturation, mid-bright BGR ~ (170, 155, 130))
        img = np.full((h, w, 3), (170, 155, 130), dtype=np.uint8)
        aspect = float(w) / float(h)
        ref_y = 0.220 if aspect >= 1.48 else 0.2878
        ref_x = _scale_center_x(0.2894, w, h)
        bw = 0.072 * min(1.0, (4.0 / 3.0) / aspect)
        bh = 0.024
        cx = ref_x + dx
        cy = ref_y + dy
        x0, x1 = int(round((cx - bw / 2) * w)), int(round((cx + bw / 2) * w))
        y0, y1 = int(round((cy - bh / 2) * h)), int(round((cy + bh / 2) * h))
        xm = (x0 + x1) // 2
        # Left half blue (US), right half red (USSR), dark outer border
        img[y0:y1, x0:xm] = (210, 90, 30)
        img[y0:y1, xm:x1] = (30, 40, 210)
        img[y0 : y0 + 2, x0:x1] = (25, 25, 25)
        img[y1 - 2 : y1, x0:x1] = (25, 25, 25)
        return img

    # 16:10 Mac unshifted
    dx0, dy0 = detect_camera_offset(_make_ocean_with_eu_banner(1024, 640, 0.0, 0.0))
    assert dx0 == 0.0 and dy0 == 0.0

    # 16:10 Mac Match 7 horizontal+vertical shift (dx=-0.026, dy=+0.008)
    dx1, dy1 = detect_camera_offset(_make_ocean_with_eu_banner(1024, 640, -0.026, 0.008))
    assert abs(dx1 - (-0.026)) <= 0.003, f"Expected dx~-0.026, got {dx1}"
    assert abs(dy1 - 0.008) <= 0.004, f"Expected dy~+0.008, got {dy1}"

    # 4:3 Windows horizontal+vertical shift (dx=+0.024, dy=-0.050)
    dx2, dy2 = detect_camera_offset(_make_ocean_with_eu_banner(1024, 768, 0.024, -0.050))
    assert abs(dx2 - 0.024) <= 0.004, f"Expected dx~+0.024, got {dx2}"
    assert abs(dy2 - (-0.050)) <= 0.004, f"Expected dy~-0.050, got {dy2}"


def test_sync_ussr_china_card_restores_ownership_when_already_flipped_to_us(monkeypatch):
    """Match 7 T5 AR1 regression: if China Card was already flipped to US in shadow before USSR's
    T5 AR1 China Card Game Log is replayed, _sync_ussr_from_gamelog_lines MUST temporarily restore
    USSR China Card ownership so SelectCard #6 commits cleanly instead of failing as illegal!"""
    from scripts import play_vs_steam_ai as pvs

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 5,
            "ar": 1,
            "phase": "ACTION_ROUND",
            "decision_player": "USSR",
            "vp": 4,
            "defcon": 2,
            "china_card_holder": "US",
            "china_card_playable": False,
            "us_hand": [61, 78, 36, 19, 80, 55, 64, 62],
            "ussr_hand": [65, 57, 71, 81, 77, 41, 29, 53],
            "preserve_existing": False,
        }
    )
    bridge.sync_board_countries({"77": [2, 2], "79": [0, 0]})

    def _fake_req(url: str, body=None, method="POST"):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(body["side"], int(body["card_id"]))
        if url.endswith("/sync_board_countries"):
            return bridge.sync_board_countries(
                body.get("countries", {}),
                china_card_holder=body.get("china_card_holder"),
                china_card_playable=body.get("china_card_playable"),
            )
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(int(body["flat_action_id"]))}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req)
    gl = [
        "Turn5,USSRAR1",
        "The China Card",
        "Place Influence(4 Ops):",
        "USSR+2inBrazil[0][2]",
        "USSR+2inVenezuela[2][4]",
    ]
    assert pvs._sync_ussr_from_gamelog_lines("http://mock", gl, bridge.summary()) is True
    sh = bridge.summary()
    assert sh["decision_player"] == "US"
    assert sh["countries"].get("79") == [0, 2]
    assert sh["countries"].get("77") == [2, 4]


def test_execute_cmc_cancel_clicks_use_ability_modal_option_button(monkeypatch):
    """Match 8 T7 AR2 regression: clicking the active Cuban Missile Crisis (#40) icon opens Playdek's
    center dialog '★ CUBAN MISSILE CRISIS ★ — Use Ability: — OPTIONS -> Remove 2 Influence from West Germany'
    with an 'X' close button at (0.205, 0.423). _execute_cmc_cancel_or_pass MUST click that blue option
    button and commit cancel in shadow — NEVER leave the modal stuck open covering the map!"""
    from scripts import play_vs_steam_ai as pvs

    dummy = np.zeros((1280, 2048, 3), dtype=np.uint8)
    clicks: list[tuple[float, float, str]] = []
    committed: list[int] = []
    stage = {"n": 0}

    def _fake_req(url: str, body=None, method="POST"):
        if url.endswith("/api/click_norm"):
            clicks.append((float(body["nx"]), float(body["ny"]), str(body.get("label", ""))))
            stage["n"] += 1
            return {"ok": True}
        if url.endswith("/commit_action"):
            committed.append(int(body["flat_action_id"]))
            return {"record": {"action_name": "PointNode #7 (West Germany)"}}
        return {"ok": True}

    def _fake_ocr(_p, _f, _roi):
        if stage["n"] == 1:
            return [
                ("CUBAN", 0.99, [0.327, 0.186]),
                ("MISSILE", 0.99, [0.492, 0.186]),
                ("CRISIS", 0.99, [0.667, 0.186]),
                ("Use Ability:", 0.98, [0.500, 0.241]),
                ("OPTIONS", 0.99, [0.628, 0.287]),
                ("X", 0.90, [0.205, 0.423]),
                ("Remove 2 Influence from", 0.97, [0.628, 0.464]),
                ("West Germany", 0.98, [0.627, 0.504]),
            ]
        return []

    monkeypatch.setattr(pvs, "_req", _fake_req)
    monkeypatch.setattr(pvs, "_capture_raw", lambda _u: dummy)
    monkeypatch.setattr(pvs, "ocr_roi", _fake_ocr)
    monkeypatch.setattr(
        pvs,
        "detect_active_effect_icon_slots",
        lambda _f: [{"side": "right", "slot": 0, "sig": "cmc_sig", "click_xy": (0.984, 0.181)}],
    )
    monkeypatch.setattr(pvs, "_has_glowing_right_circle", lambda _f: False)
    monkeypatch.setattr(pvs, "has_modal_confirm_circle", lambda _f: False)
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    prop = {
        "ui_intent": "country",
        "target_country_id": 7,
        "target_country_name": "West Germany",
        "flat_action_id": 123,
    }
    ok = pvs._execute_cmc_cancel_or_pass(
        "http://hud",
        "http://eng",
        None,
        dummy,
        {"7": [0.431, 0.177]},
        prop,
        {"cmc_sig": 40},
    )
    assert ok is True
    assert committed == [123]
    assert len(clicks) == 2
    assert clicks[0][2] == "Open CMC Cancel Prompt"
    assert abs(clicks[1][0] - 0.627) < 0.01 and abs(clicks[1][1] - 0.504) < 0.01


def test_sync_live_hud_scalars_blocks_2frame_vp_delta_popup_sign_flip(monkeypatch):
    """Match 9 T4 AR3 regression: Playdek's floating red '+1 USSR' VP-gain animation sliding over
    a '+16 US' VP badge transiently read as vp=-1 for 2 frames. _sync_live_hud_scalars MUST require
    4 agreeing frames for sign-flipping >=6 VP jumps so shadow VP (+16) is never corrupted to -1!"""
    from scripts import play_vs_steam_ai as pvs

    pvs._PENDING_VP_JUMP = None
    pvs._PENDING_VP_JUMP_COUNT = 0
    synced: list[dict] = []

    def _fake_req(url: str, body=None, method="POST"):
        if url.endswith("/sync_scalars"):
            synced.append(dict(body))
            return {"changed": body}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req)
    sh = {"decision_player": "US", "waiting_for_die": None, "resolving_card_id": 0, "vp": 16, "defcon": 2, "turn": 4, "phase": "ACTION_ROUND"}
    hud_popup = {"vp": -1, "defcon": 2, "turn": 4, "ar": 3, "active_side": "US", "is_headline": False}
    # 3 consecutive glitch frames must STILL be rejected (requires 4!)
    for _ in range(3):
        pvs._sync_live_hud_scalars("http://eng", hud_popup, sh)
    assert synced == []
    # 4th consecutive frame confirms a genuine sync
    pvs._sync_live_hud_scalars("http://eng", hud_popup, sh)
    assert synced == [{"vp": -1}]


def test_headline_missile_envy_preinjects_wrapped_ask_not_card(monkeypatch):
    """Match 9 T5 Headline regression: US Headlined #49 Missile Envy vs USSR #55 Willy Brandt, and
    the Game Log wrapped USSR's revealed card across two lines:
      'USSRreveals\"AskNotWhat', 'Your Country...\"*'
    _sync_ussr_from_gamelog_lines MUST pre-inject #77 into USSR's shadow hand BEFORE committing #55!"""
    from scripts import play_vs_steam_ai as pvs

    bridge = _make_test_bridge()
    bridge.import_board_state(
        {
            "turn": 5,
            "ar": 0,
            "phase": "HEADLINE",
            "decision_player": "US",
            "vp": 14,
            "defcon": 3,
            "us_hand": [49, 62, 66, 72, 10, 54, 74, 59, 3],
            # Include a 4-Ops dummy card (#23 Marshall Plan) in USSR's guessed hand!
            # Without capping ops <= 3, ts_engine would force Missile Envy to steal #23 instead of #77!
            "ussr_hand": [55, 23, 1, 2, 4, 5, 7, 8, 9],
            "preserve_existing": False,
        }
    )
    # US commits Headline #49 Missile Envy first
    leg_us = bridge.legal_actions()
    act_49 = next(a for a in leg_us if a.get("target_card_id") == 49)
    bridge.commit_action(int(act_49["flat_action_id"]))

    def _fake_req(url: str, body=None, method="POST"):
        if url.endswith("/summary"):
            return bridge.summary()
        if url.endswith("/legal_actions"):
            return {"actions": bridge.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return bridge.ensure_card_in_hand(body["side"], int(body["card_id"]))
        if url.endswith("/sync_observed_hand"):
            return bridge.sync_observed_hand(
                body["side"],
                body["card_ids"],
                mark_known=bool(body.get("mark_known", False)),
                preserve_min_size=bool(body.get("preserve_min_size", False)),
            )
        if url.endswith("/commit_action"):
            return {"record": bridge.commit_action(int(body["flat_action_id"]))}
        if url.endswith("/sync_scalars"):
            return {"changed": {}}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req)
    gl = [
        "DEFCoNimprovesto3",
        "USSRHeadlinesWillyBrandt*",
        "USHeadlinesMissileEnvy",
        "Event:Missile Envy",
        'USSRreveals"AskNotWhat',
        'Your Country..."*',
        'Event:"AskNotWhatYour',
        'Country...*',
    ]
    assert pvs._sync_ussr_from_gamelog_lines("http://mock", gl, bridge.summary()) is True
    # Shadow MUST now hand control directly to US resolving #77 ("Ask Not...") so our neural model picks discards!
    sh_after = bridge.summary()
    assert sh_after["decision_player"] == "US", f"Expected US to resolve #77 Ask Not, got {sh_after['decision_player']}"
    assert int(sh_after["resolving_card_id"]) == 77, f"Expected resolving_card_id=77, got {sh_after['resolving_card_id']}"



def test_strip_lone_gunman_ussr_ops_and_ussr_cmc_cuba_cancel(monkeypatch):
    from scripts import play_ussr_vs_steam_ai as pussr
    from scripts import play_vs_steam_ai as pvs

    # 1. Exact Match-8 T7 AR3 Game Log: US played #62 Lone Gunman for 1 Op (+1 Zaire), triggering
    #    USSR's 1-Op Coup in Angola -> strip USSR's post-Event lines so US sync sees ONLY +1 Zaire!
    m8_lg_lines = [
        '"LoneGunman',
        'PlaceInfluence(1Ops):',
        'US +1 inZaire[1][0]',
        'Event:"LoneGunman',
        'USrevealsKoreanWar*',
        'Coup(1Ops):',
        'Target:Angola',
        'SUCCESS:3[+1-2x1=2]',
    ]
    stripped = pussr._strip_lone_gunman_ussr_ops(m8_lg_lines)
    assert stripped == ['"LoneGunman', 'PlaceInfluence(1Ops):', 'US +1 inZaire[1][0]']
    assert all("coup" not in s.lower() and "angola" not in s.lower() for s in stripped)

    # 2. _execute_cmc_cancel_or_pass supports USSR cancelling CMC (#40) via Cuba (#71) modal option!
    clicks: list[tuple[float, float, str]] = []
    committed: list[int] = []
    dummy = np.zeros((900, 1600, 3), dtype=np.uint8)
    ocr_calls = iter([
        [],  # before clicking icon
        [
            ("CUBAN MISSILE CRISIS", 0.99, [0.50, 0.22]),
            ("Use Ability:", 0.99, [0.50, 0.30]),
            ("OPTIONS", 0.99, [0.62, 0.38]),
            ("Remove 2 Influence from Cuba", 0.99, [0.627, 0.504]),
            ("X", 0.99, [0.205, 0.423]),
        ],
        [],  # after clicking option -> modal closed!
    ])
    monkeypatch.setattr(pvs, "detect_active_effect_icon_slots", lambda _f: [{"side": "USSR", "slot": 0, "sig": "cmc_u", "click_xy": [0.985, 0.184]}])
    monkeypatch.setattr(pvs, "ocr_roi", lambda _p, _f, _roi: next(ocr_calls))
    monkeypatch.setattr(pvs, "_capture_raw", lambda _u: dummy)
    monkeypatch.setattr(pvs, "_has_glowing_right_circle", lambda _f: False)
    monkeypatch.setattr(pvs, "has_modal_confirm_circle", lambda _f: False)
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    def fake_req(url: str, body=None, method="POST"):
        if url.endswith("/api/click_norm"):
            clicks.append((float(body["nx"]), float(body["ny"]), str(body.get("label", ""))))
            return {"ok": True}
        if url.endswith("/commit_action"):
            committed.append(int(body["flat_action_id"]))
            return {"ok": True}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", fake_req)
    prop = {"ui_intent": "country", "target_country_id": 71, "target_country_name": "Cuba", "flat_action_id": 456}
    ok = pvs._execute_cmc_cancel_or_pass("http://hud", "http://eng", None, dummy, {"71": [0.223, 0.391]}, prop, {"cmc_u": 40})
    assert ok is True
    assert committed == [456]
    assert len(clicks) == 2
    assert clicks[0][2] == "Open CMC Cancel Prompt"
    assert clicks[1][2] == "Cancel CMC Cuba"


def test_match9_cambridge_five_asia_region_and_zoomed_scoring_overlay():
    from alpha_struggle.steam_bridge.playdek_ui import has_zoomed_scoring_card_overlay
    from scripts import play_ussr_vs_steam_ai as pussr

    # 1. Match 9 T2 Headline #104 The Cambridge Five: US revealed Asia Scoring (#1) -> Asia countries allowed, Italy (#10) forbidden!
    rev = pussr._extract_cambridge_five_scoring_ids(["TheCambridgeFive&RedScare/Purge", "USrevealsAsiaScoring"])
    assert rev == [1]
    allowed = pussr._countries_for_scoring_cards(rev)
    assert 32 in allowed and 33 in allowed  # Pakistan, India
    assert 10 not in allowed                # Italy (Europe) NOT allowed!

    # 2. Match 9 T4 AR4 #38 Southeast Asia Scoring* zoomed white-bordered card overlay detected BEFORE confirm circle!
    overlay = np.full((900, 1600, 3), 40, dtype=np.uint8)
    overlay[int(0.10 * 900) : int(0.16 * 900), int(0.36 * 1600) : int(0.64 * 1600)] = 245
    overlay[int(0.73 * 900) : int(0.78 * 900), int(0.36 * 1600) : int(0.64 * 1600)] = 245
    assert has_zoomed_scoring_card_overlay(overlay) is True


def test_match10_flip_clock_turn09_closing_and_optional_ar8_pass(monkeypatch):
    from alpha_struggle.steam_bridge.playdek_ui import read_top_hud
    from scripts import play_vs_steam_ai as pvs

    # 1. Flip-clock Turn "09" morphological closing fallback when wide strip & raw turn48 miss the split digit
    frame = np.full((1280, 2048, 3), 30, dtype=np.uint8)
    seen_tags: list[str] = []

    class FakePerceptor:
        def ocr_roi(self, _frame, _roi):
            return []

        def ocr_crop_cached(self, crop, tag="default"):
            seen_tags.append(tag)
            if tag == "turn48_closed":
                return [([[0, 0], [50, 0], [50, 40], [0, 40]], "09", 0.91)]
            return []

        def _get_ocr(self):
            def _ocr(_img):
                return [], None
            return _ocr

    hud = read_top_hud(FakePerceptor(), frame)
    assert "turn48_closed" in seen_tags
    assert hud["turn"] == 9

    # 2. _finish_current_ussr_card_substeps passes optional Space-Box-7 AR8 (SELECT_CARD + allow_early_stop=True)
    # without EVER inventing a placeholder USSR card!
    states = [
        {
            "is_terminal": False,
            "waiting_for_die": None,
            "decision_player": "USSR",
            "decision_type": "SELECT_CARD",
            "resolving_card_id": 0,
            "allow_early_stop": True,
        },
        {
            "is_terminal": False,
            "waiting_for_die": None,
            "decision_player": "US",
            "decision_type": "SELECT_CARD",
            "resolving_card_id": 0,
            "allow_early_stop": False,
        },
    ]
    committed: list[int] = []

    def fake_req(url, payload=None):
        if url.endswith("/summary"):
            return states[min(len(committed), len(states) - 1)]
        if url.endswith("/legal_actions"):
            return {
                "actions": [
                    {"ui_intent": "select_card", "target_card_id": 84, "flat_action_id": 83},
                    {"ui_intent": "confirm_done", "semantic_button": "confirm_done", "flat_action_id": 208},
                ]
            }
        if url.endswith("/commit_action"):
            committed.append(int(payload["flat_action_id"]))
            return {"record": {"action_name": "CONFIRM_DONE / PASS", "vp": -4, "defcon": 3}}
        raise AssertionError(f"unexpected {url}")

    monkeypatch.setattr(pvs, "_req", fake_req)
    n_done = pvs._finish_current_ussr_card_substeps("http://eng")
    assert n_done == 1
    assert committed == [208]


def test_match10_missile_envy_pre_stolen_hint_and_forfeit_game_over(monkeypatch):
    from alpha_struggle.steam_bridge.playdek_menu import classify_playdek_screen
    from scripts import play_vs_steam_ai as pvs

    # 1. Opponent timeout / forfeit GAME RESULTS modal MUST classify as game_over
    forfeit_lines = [
        "GAME",
        "RESULTS:",
        "american bot",
        "against all odds,",
        "triumphs over the",
        "socialist forces of",
        "sovietunion_robot",
        "Your Opponent has Forfeited the Game!",
    ]
    assert classify_playdek_screen(forfeit_lines) == "game_over"

    # 2. Match 10 T5 Headline: US headlined #49 Missile Envy vs USSR #104 The Cambridge Five;
    # stolen card #28 Suez Crisis passed via pre_stolen_cid_hint (read from zoomed preview before closing)
    # MUST be pre-injected BEFORE committing USSR's #104 Headline even when floating dock OCR returns None!
    preinjected: list[tuple[int, int | None]] = []
    committed_hl: list[int] = []

    monkeypatch.setattr(pvs, "has_center_card_preview", lambda _f: True)
    monkeypatch.setattr(pvs, "ocr_roi", lambda _p, _f, roi: [("The Cambridge Five", 0.95, [0.84, 0.08])] if roi[0] > 0.7 else [])
    monkeypatch.setattr(pvs, "read_floating_event_card", lambda _p, _f: None)
    monkeypatch.setattr(
        pvs,
        "_preinject_missile_envy_stolen_card",
        lambda _eng, _sh, cid, ussr_hl_cid=None: preinjected.append((int(cid), ussr_hl_cid)) or True,
    )

    def fake_req(url, payload=None):
        if url.endswith("/ensure_card_in_hand"):
            return {"ok": True}
        if url.endswith("/legal_actions"):
            return {"actions": [{"target_card_id": 104, "flat_action_id": 103, "action_name": "SelectCard #104"}]}
        if url.endswith("/commit_action"):
            committed_hl.append(int(payload["flat_action_id"]))
            return {"record": {"action_name": "SelectCard #104 (The Cambridge Five)", "vp": -5, "defcon": 3}}
        if url.endswith("/summary"):
            return {"phase": "HEADLINE", "decision_player": "US", "decision_type": "SELECT_OP_MODE", "resolving_card_id": 0}
        raise AssertionError(f"unexpected {url}")

    monkeypatch.setattr(pvs, "_req", fake_req)
    shadow = {
        "turn": 5,
        "phase": "HEADLINE",
        "decision_player": "USSR",
        "decision_type": "SELECT_CARD",
        "us_hand": [{"id": 69}, {"id": 63}],
        "ussr_hand": [{"id": 104}, {"id": 90}],
        "history": [{"side": "US", "action_name": "SelectCard #49 (Missile Envy)"}],
    }
    ok = pvs._align_shadow_to_us_event(
        "http://hud",
        "http://eng",
        None,
        np.zeros((100, 100, 3), dtype=np.uint8),
        {},
        {"turn": 5},
        shadow,
        pre_stolen_cid_hint=28,
    )
    assert ok is True
    assert preinjected == [(28, 104)]
    assert committed_hl == [103]


def test_match13_ar1_tehran_while_shadow_in_headline_reads_missile_envy_tab_first(monkeypatch):
    from scripts import play_vs_steam_ai as pvs

    # Match 13 T5 AR1: Steam is ALREADY in AR1 USSR (#108 Our Man in Tehran floating card) while shadow
    # is still in T5 HEADLINE (US headlined #31 Red Scare/Purge, USSR headlined #49 Missile Envy which
    # already moved #49 into US's hand!). _align_shadow_to_us_event MUST read 'Turn 5, Headline Phase:
    # Missile Envy & Red Scare/Purge' (NOT floating #108!) and then fall through to AR1 #108 EVENT_FIRST!
    committed: list[int] = []
    ensured: list[int] = []
    stage = {"n": 0}

    monkeypatch.setattr(pvs, "has_center_card_preview", lambda _f: True)
    monkeypatch.setattr(pvs, "read_floating_event_card", lambda _p, _f: (108, "Our Man in Tehran", 0.99))

    def fake_ocr(_p, _f, roi):
        if roi[1] >= 0.90:
            return [
                ("Turn 5, Headline Phase", 0.98, [0.78, 0.96]),
                ("Missile Envy & Red Scare/Purge", 0.97, [0.79, 0.98]),
            ]
        return []

    monkeypatch.setattr(pvs, "ocr_roi", fake_ocr)

    def fake_req(url, payload=None):
        if url.endswith("/ensure_card_in_hand"):
            ensured.append(int(payload["card_id"]))
            return {"ok": True}
        if url.endswith("/legal_actions"):
            if stage["n"] == 0:
                return {"actions": [{"target_card_id": 49, "flat_action_id": 48, "action_name": "SelectCard #49"}]}
            if stage["n"] == 1:
                return {"actions": [{"target_card_id": 108, "flat_action_id": 107, "action_name": "SelectCard #108"}]}
            return {"actions": [{"semantic_button": "play_mode_event", "flat_action_id": 110, "action_name": "Resolution: EVENT"}]}
        if url.endswith("/commit_action"):
            committed.append(int(payload["flat_action_id"]))
            stage["n"] += 1
            return {"record": {"action_name": f"aid={payload['flat_action_id']}", "vp": -6, "defcon": 3}}
        if url.endswith("/summary"):
            if stage["n"] == 1:
                return {"turn": 5, "ar": 1, "phase": "ACTION_ROUND", "decision_player": "USSR", "decision_type": "SELECT_CARD", "us_hand": [{"id": 49}]}
            if stage["n"] == 2:
                return {"turn": 5, "ar": 1, "phase": "ACTION_ROUND", "decision_player": "USSR", "decision_type": "SELECT_PLAY_MODE", "us_hand": [{"id": 49}]}
            return {"turn": 5, "ar": 1, "phase": "ACTION_ROUND", "decision_player": "US", "decision_type": "SELECT_CARD", "resolving_card_id": 108, "us_hand": [{"id": 49}]}
        raise AssertionError(f"unexpected {url}")

    monkeypatch.setattr(pvs, "_req", fake_req)
    shadow = {
        "turn": 5,
        "ar": 0,
        "phase": "HEADLINE",
        "decision_player": "USSR",
        "decision_type": "SELECT_CARD",
        "us_hand": [{"id": 49}, {"id": 58}],
        "history": [{"side": "US", "action_name": "SelectCard #31 (Red Scare/Purge)"}],
    }
    ok = pvs._align_shadow_to_us_event(
        "http://hud",
        "http://eng",
        None,
        np.zeros((100, 100, 3), dtype=np.uint8),
        {},
        {"turn": 5, "ar": 1},
        shadow,
    )
    assert ok is True
    assert ensured == [49, 108]
    assert committed == [48, 107, 110]


def test_matches10_to_14_audit_fixes_space_event_missile_envy_4op_and_stale_vp(monkeypatch):
    from scripts import play_vs_steam_ai as pvs

    # 1. Match 13 L471: #18 Captured Nazi Scientist* Game Log says 'Event:CapturedNaziScientist* ... SpaceRace.'
    # MUST replay as mode='event' (NEVER 'space' -> FallbackMode(space))!
    committed_modes: list[int] = []

    def fake_req_space(url, payload=None):
        if url.endswith("/summary"):
            if committed_modes:
                return {"turn": 3, "ar": 4, "phase": "ACTION_ROUND", "decision_player": "US", "decision_type": "SELECT_CARD", "us_hand": [], "ussr_hand": []}
            return {
                "turn": 3,
                "ar": 4,
                "phase": "ACTION_ROUND",
                "decision_player": "USSR",
                "decision_type": "SELECT_PLAY_MODE",
                "pending_op_card_id": 18,
                "us_hand": [],
                "ussr_hand": [],
            }
        if url.endswith("/legal_actions"):
            return {
                "actions": [
                    {"semantic_button": "play_mode_event", "flat_action_id": 110, "action_name": "Resolution: EVENT"},
                    {"semantic_button": "play_mode_ops_influence", "flat_action_id": 112, "action_name": "Resolution: OPS_INFLUENCE"},
                ]
            }
        if url.endswith("/commit_action"):
            committed_modes.append(int(payload["flat_action_id"]))
            return {"record": {"action_name": "Resolution: EVENT", "vp": -3, "defcon": 2}}
        raise AssertionError(f"unexpected {url}")

    monkeypatch.setattr(pvs, "_req", fake_req_space)
    pvs._sync_ussr_from_gamelog_lines(
        "http://eng",
        ["Turn3,USSRAR4", "Captured Nazi Scientist*", "Event:CapturedNaziScientist*", "USSRadvancesto2inthe", "SpaceRace."],
        {"turn": 3, "ar": 4, "phase": "ACTION_ROUND", "decision_player": "USSR", "decision_type": "SELECT_PLAY_MODE", "pending_op_card_id": 18, "us_hand": [], "ussr_hand": []},
    )
    assert committed_modes == [110]

    # 2. Match 12 L875: _preinject_missile_envy_stolen_card for a 4-Op stolen card (#59 Flower Power)
    # MUST evict OTHER 4-Op dummy cards (e.g. #23 Marshall Plan, #34 Nuclear Test Ban) so #59 is unique max!
    synced_hands: list[list[int]] = []

    def fake_req_me(url, payload=None):
        if url.endswith("/sync_observed_hand"):
            synced_hands.append(list(payload["card_ids"]))
            return {"ok": True}
        raise AssertionError(f"unexpected {url}")

    monkeypatch.setattr(pvs, "_req", fake_req_me)
    sh_me = {
        "turn": 6,
        "us_hand": [{"id": 49}],
        "ussr_hand": [{"id": 38}, {"id": 23}, {"id": 34}, {"id": 54}],
    }
    assert pvs._preinject_missile_envy_stolen_card("http://eng", sh_me, 59, ussr_hl_cid=38) is True
    assert len(synced_hands) == 1
    assert 59 in synced_hands[0] and 38 in synced_hands[0]
    assert 23 not in synced_hands[0] and 34 not in synced_hands[0]

    # 3. Match 14 L867/1060: _sync_live_hud_scalars MUST NOT overwrite freshly scored US VP (+4) with
    # Steam's stale pre-Banner-Continue 'AR 6: USSR' VP (-2)!
    scalar_calls: list[dict] = []
    monkeypatch.setattr(pvs, "_req", lambda url, payload=None: scalar_calls.append(payload) or {})
    pvs._sync_live_hud_scalars(
        "http://eng",
        {"vp": -2, "defcon": 2, "turn": 5, "ar": 6, "active_side": "USSR"},
        {"turn": 5, "ar": 6, "phase": "ACTION_ROUND", "decision_player": "US", "vp": 4, "defcon": 2, "resolving_card_id": 0},
    )
    assert scalar_calls == []


def test_match10_headline_artwork_text_prefix_match_reagan_bombs_libya(monkeypatch):
    from scripts import play_ussr_vs_steam_ai as pussr

    # Exact Match-10 T9 Headline Space-4 top-left dock OCR for #84 Reagan Bombs Libya*, where photo text
    # ('BENINAAHDELD', '15ARR') below the card title diluted full-string fuzzy matching!
    dummy = np.zeros((900, 1600, 3), dtype=np.uint8)

    def fake_ocr(_p, _f, roi):
        if roi[0] < 0.20 and roi[1] < 0.20:
            return [
                ("REAGAN", 0.996, [0.141, 0.049]),
                ("BOMBSLIBYA*", 0.990, [0.141, 0.064]),
                ("BENINAAHDELD", 0.725, [0.132, 0.079]),
                ("15ARR", 0.598, [0.123, 0.087]),
                ("2", 0.947, [0.141, 0.139]),
            ]
        if roi[0] >= 0.60 and roi[1] >= 0.60:
            return [("THE", 0.997, [0.718, 0.707]), ("REFORMER*", 0.996, [0.718, 0.722])]
        return []

    monkeypatch.setattr(pussr, "ocr_roi", fake_ocr)
    us_hl, ussr_hl = pussr._detect_revealed_headline_pair(None, dummy, turn=9, known_ussr_cid=87)
    assert us_hl == 84   # Reagan Bombs Libya*
    assert ussr_hl == 87  # The Reformer*


def test_match11_right_menu_ignores_de_gaulle_tooltip_influence_text():
    from scripts import auto_play_steam as aps
    from scripts import play_vs_steam_ai as pvs

    # Exact Match-11 T1 AR5 OCR from lingering #17 De Gaulle Leads France* effect-icon tooltip:
    # MUST NOT trigger `_right_menu_ocr_ready` or `_match_right_button(..., "op_mode_influence")`!
    tooltip_items = [
        ("DE GAULLE LEADS FRANCE*", 0.99, [0.91, 0.30]),
        ("Remove 2 US Influence inFrance,", 0.96, [0.927, 0.437]),
        ("add 1 USSR Influence in France.", 0.95, [0.927, 0.465]),
    ]
    assert pvs._right_menu_ocr_ready(tooltip_items) is False
    assert aps._match_right_button(tooltip_items, "op_mode_influence") is None
    assert aps._match_right_button(tooltip_items, "play_mode_ops_influence") is None

    # Real Playdek right-side Place Influence button STILL matches cleanly!
    real_menu = [("Place Influence", 0.99, [0.879, 0.355]), ("Coup Attempt", 0.98, [0.879, 0.487])]
    assert pvs._right_menu_ocr_ready(real_menu) is True
    hit = aps._match_right_button(real_menu, "op_mode_influence")
    assert hit is not None and hit[0] == "Place Influence"


def test_match12_quagmire_failure_modal_and_salt_recover_button(monkeypatch):
    from alpha_struggle.steam_bridge.playdek_ui import classify_playdek_modal, match_event_choice_button
    from scripts import play_ussr_vs_steam_ai as pussr

    # 1. Exact Match-12 T8 AR1 Playdek Quagmire modal (Playdek prints 'BEAR TRAP' header + 'QUAGMIRE*' +
    #    discarded 'OPEC' + 'FAILURE..') MUST classify as 'trap_result' and extract discarded #61 OPEC (NOT #42)!
    q_lines = [
        "BEAR TRAP",
        "Drag card to target field to attempt to break trap. Scoring cards ignore trap.",
        "QUAGMIRE*",
        "OPEC",
        "FAILURE..",
        "★3★",
        "★3★",
    ]
    assert classify_playdek_modal(q_lines) == "trap_result"

    dummy = np.zeros((900, 1600, 3), dtype=np.uint8)
    monkeypatch.setattr(pussr, "ocr_roi", lambda _p, _f, _roi: [(ln, 0.99, [0.5, 0.3]) for ln in q_lines])
    monkeypatch.setattr(pussr, "count_playdek_die_pips", lambda _f, roi=None: 5)
    kind, _ls, cid, _cty, d1, _d2 = pussr._inspect_modal(None, dummy, turn=8, roller_side="US")
    assert kind == "trap_result"
    assert cid == 61  # OPEC (NOT #42 Quagmire!)
    assert d1 == 5

    # 2. Exact Match-12 T8 AR4 SALT Negotiations 'Recover Wargames' button matches event_confirm_card!
    salt_items = [("To U.S.A.", 0.92, [0.91, 0.36]), ("Recover Wargames", 0.97, [0.879, 0.421])]
    hit = match_event_choice_button(salt_items, "event_confirm_card")
    assert hit is not None and hit[0] == "Recover Wargames"


def test_match13_missile_envy_us_reveals_flower_power(monkeypatch):
    from scripts import play_ussr_vs_steam_ai as pussr

    # Exact Match-13 T5 Headline Game Log: USSR played #49 Missile Envy, US revealed #59 Flower Power*!
    # `_sync_us_from_gamelog_lines` MUST inject & commit #59 (NOT fallback to a US event like #23 Marshall Plan).
    ensured: list[tuple[str, int]] = []
    committed: list[int] = []

    def fake_req(url: str, body=None, method="POST"):
        if url.endswith("/summary"):
            return {
                "turn": 5,
                "ar": 0,
                "phase": "HEADLINE",
                "decision_player": "US",
                "decision_type": "SELECT_CARD",
                "resolving_card_id": 49,
                "ussr_hand": [],
                "waiting_for_die": None,
            }
        if url.endswith("/ensure_card_in_hand"):
            ensured.append((str(body["side"]), int(body["card_id"])))
            return {"ok": True}
        if url.endswith("/legal_actions"):
            return {
                "actions": [
                    {"ui_intent": "select_card", "target_card_id": 23, "flat_action_id": 22, "action_name": "SelectCard #23"},
                    {"ui_intent": "select_card", "target_card_id": 59, "flat_action_id": 58, "action_name": "SelectCard #59"},
                ]
            }
        if url.endswith("/commit_action"):
            committed.append(int(body["flat_action_id"]))
            return {"record": {"action_name": "SelectCard #59 (Flower Power)", "vp": -6, "defcon": 3}}
        raise AssertionError(f"Unexpected RPC {url}")

    monkeypatch.setattr(pussr, "_req", fake_req)
    from scripts import play_vs_steam_ai as pvs
    monkeypatch.setattr(pvs, "_req", fake_req)

    gl_lines = [
        "MissileEnvy&RedScare/Purge",
        "DEFCONimprovesto3",
        "USSRHeadlinesMissileEnvy",
        "USHeadlinesRedScare/Purge",
        "Event:RedScare/Purge",
        "RedScare/Purgeisnowinplay.",
        "Event:MissileEnvy",
        "USrevealsFlowerPower*",
    ]
    ok = pussr._sync_us_from_gamelog_lines("http://eng", gl_lines, fake_req("http://eng/summary"))
    assert ok is True
    assert ("US", 59) in ensured
    assert committed == [58]


def test_match14_cmc_icon_ignores_preexisting_remove_prompt(monkeypatch):
    """Match 14 regression: when the top banner ALREADY shows a map removal prompt (e.g.
    #99 Pershing II Deployed 'Even AR7: US Remove 3 Influence' OCR'd as 'remove3lnfluence'),
    clicking an unrelated active-effect icon must NOT match 'remove' in pop_top_flat and
    falsely cache that icon as #40 Cuban Missile Crisis."""
    from scripts import play_vs_steam_ai as pvs

    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    slot = {"side": "left", "row": 0, "slot": 4, "sig": "left:r0:4:abc", "click_xy": (0.04, 0.25)}
    monkeypatch.setattr(pvs, "detect_active_effect_icon_slots", lambda _f: [slot])
    monkeypatch.setattr(pvs, "_capture_raw", lambda _u: frame)
    monkeypatch.setattr(pvs, "has_center_card_preview", lambda _f: False)
    monkeypatch.setattr(pvs, "has_modal_confirm_circle", lambda _f: False)
    monkeypatch.setattr(pvs, "_has_colored_continue_btn", lambda _f: False)
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    def fake_ocr(_p, _f, roi):
        if roi == [0.22, 0.06, 0.78, 0.14]:
            return [("even ar7:us remove3lnfluence 5 5", 0.9, (0.5, 0.09))]
        if roi == [0.00, 0.19, 0.24, 0.66]:
            return [("Warsaw Pact Formed", 0.95, (0.10, 0.30))]
        return []

    monkeypatch.setattr(pvs, "ocr_roi", fake_ocr)

    synced: list[dict] = []

    def fake_req(url: str, body=None, method="POST"):
        if url.endswith("/sync_active_effects"):
            synced.append(dict(body or {}))
            return {"active_effects": ["WARSAW_PACT_FORMED"], "added": ["WARSAW_PACT_FORMED"], "removed": []}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", fake_req)

    icon_cache: dict[str, int] = {}
    sigs = pvs._sync_active_effect_icons(
        "http://hud",
        "http://eng",
        object(),
        frame,
        icon_cache,
        [],
        shadow={"active_effects": [], "history": []},
    )
    assert sigs == ["left:r0:4:abc"]
    assert icon_cache["left:r0:4:abc"] == 16
    assert synced and synced[0]["active_card_ids"] == [16]
    assert synced[0].get("cmc_us") is None


def test_match14_cmc_not_inferred_from_ops_selectcard_and_preserves_nuclear_subs(monkeypatch):
    """Match 14 T7 AR2 regression: if US played #40 Cuban Missile Crisis for Ops (so SelectCard #40
    is in recent_hist, but CMC_ACTIVE_US is NOT in active_effects), a brand-new row-1 US icon (#41
    Nuclear Subs) must be inspected normally and NEVER mislabeled as #40 CMC."""
    from scripts import play_vs_steam_ai as pvs

    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    slot = {"side": "left", "row": 1, "slot": 0, "sig": "left:r1:0:nuc", "click_xy": (0.0165, 0.181)}
    monkeypatch.setattr(pvs, "detect_active_effect_icon_slots", lambda _f: [slot])
    monkeypatch.setattr(pvs, "_capture_raw", lambda _u: frame)
    monkeypatch.setattr(pvs, "has_center_card_preview", lambda _f: False)
    monkeypatch.setattr(pvs, "has_modal_confirm_circle", lambda _f: False)
    monkeypatch.setattr(pvs, "_has_colored_continue_btn", lambda _f: False)
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    def fake_ocr(_p, _f, roi):
        if roi == [0.00, 0.19, 0.24, 0.66]:
            return [("Nuclear Subs", 0.96, (0.08, 0.30))]
        return []

    monkeypatch.setattr(pvs, "ocr_roi", fake_ocr)

    synced: list[dict] = []

    def fake_req(url: str, body=None, method="POST"):
        if url.endswith("/sync_active_effects"):
            synced.append(dict(body or {}))
            return {"active_effects": ["NUCLEAR_SUBS_ACTIVE"], "added": [], "removed": []}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", fake_req)

    icon_cache: dict[str, int] = {}
    pvs._sync_active_effect_icons(
        "http://hud",
        "http://eng",
        object(),
        frame,
        icon_cache,
        [],
        shadow={
            "active_effects": ["NUCLEAR_SUBS_ACTIVE"],
            "history": [
                {"side": "US", "action_name": "SelectCard #40 (Cuban Missile Crisis)"},
                {"side": "US", "action_name": "Resolution: OPS_INFLUENCE / OpMode: INFLUENCE"},
            ],
        },
    )
    assert icon_cache["left:r1:0:nuc"] == 41
    assert synced and synced[0]["active_card_ids"] == [41]
    assert synced[0].get("cmc_us") is None


def test_match14_north_sea_oil_icon_never_clears_or_resets_turn_local_active():
    """Match 14 T8/T9 regression: #86 North Sea Oil's permanent Row-0 icon must ONLY sync
    NORTH_SEA_OIL_PLAYED — never clearing T8's NORTH_SEA_OIL_ACTIVE on missed icon OCR,
    and never re-setting NORTH_SEA_OIL_ACTIVE on T9/T10 when the permanent icon remains."""
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge, _get_ts

    ts = _get_ts()
    bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
    bridge.state = ts.GameState()
    ts.Engine.init_game(bridge.state, 42)
    bridge.autosave_path = None
    bridge._autosave = lambda: None

    # Turn 8: NORTH_SEA_OIL_ACTIVE is active -> icon sync missing #86 must NOT clear it!
    bridge.state.set_flag(ts.EffectBits.NORTH_SEA_OIL_ACTIVE)
    bridge.state.set_flag(ts.EffectBits.NORTH_SEA_OIL_PLAYED)
    res_t8 = bridge.sync_active_effects(active_card_ids=[21, 106], clear_missing=True)
    assert "NORTH_SEA_OIL_ACTIVE" not in (res_t8.get("cleared") or [])
    assert bridge.state.has_flag(ts.EffectBits.NORTH_SEA_OIL_ACTIVE)

    # Turn 9: turn cleanup cleared NORTH_SEA_OIL_ACTIVE -> seeing #86 Row-0 icon must NOT re-enable it!
    bridge.state.clear_flag(ts.EffectBits.NORTH_SEA_OIL_ACTIVE)
    res_t9 = bridge.sync_active_effects(active_card_ids=[21, 86, 106], clear_missing=True)
    assert "NORTH_SEA_OIL_ACTIVE" not in (res_t9.get("added") or [])
    assert not bridge.state.has_flag(ts.EffectBits.NORTH_SEA_OIL_ACTIVE)
    assert bridge.state.has_flag(ts.EffectBits.NORTH_SEA_OIL_PLAYED)


def test_match14_abm_treaty_and_glasnost_defcon2_battleground_coup_commits_event_first(monkeypatch):
    """Match 14 T6 AR4 (#57 ABM Treaty) & T8 AR3 (#90 Glasnost) regression: when Playdek shows
    a US battleground `coup_result` modal at DEFCON 2 while live DEFCON stays 2 (no Nuclear Subs),
    _sync_us_from_gamelog_lines must commit Event / Event-First BEFORE Coup so shadow raises
    DEFCON 2->3->2 instead of triggering a phantom DEFCON-1 terminal!"""
    from scripts import play_ussr_vs_steam_ai as pussr
    from scripts import play_vs_steam_ai as pvs
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge, _get_ts

    ts = _get_ts()

    def _run_case(turn: int, card_id: int, country_id: int, die: int):
        bridge = ShadowEngineBridge.__new__(ShadowEngineBridge)
        bridge.state = ts.GameState()
        ts.Engine.init_game(bridge.state, 42)
        bridge.autosave_path = None
        bridge._autosave = lambda: None
        bridge.macro_influence = False
        bridge.step_count = 0
        bridge.synced_turns = {"US": turn, "USSR": turn}
        bridge.history = []
        bridge.model_update = 0
        bridge.model_label = "test"
        bridge.backend_kind = "test"
        bridge.device = "cpu"
        bridge.use_mcts = False
        bridge._space_attempts_by_turn = {}
        bridge._pre_select_card_snapshot = None
        bridge._pre_select_card_id = None
        bridge.import_board_state(
            {
                "turn": turn,
                "ar": 4,
                "phase": "ACTION_ROUND",
                "decision_player": "US",
                "vp": 3,
                "defcon": 2,
                "ussr_hand": [10, 11, 12, 13],
            }
        )
        bridge.state.set_country(country_id, 0, 3)  # USSR influence in target battleground

        def fake_req(url: str, body=None, method="POST"):
            if url.endswith("/summary"):
                return bridge.summary()
            if url.endswith("/legal_actions"):
                return {"actions": bridge.legal_actions()}
            if url.endswith("/ensure_card_in_hand"):
                return bridge.ensure_card_in_hand(body["side"], body["card_id"], force_from_opp=bool(body.get("force_from_opp")))
            if url.endswith("/commit_action"):
                return {"record": bridge.commit_action(body["flat_action_id"])}
            if url.endswith("/commit_die_roll"):
                return {"record": bridge.commit_die_roll(body["roller_die"], body.get("opp_die", 0))}
            return {"ok": True}

        monkeypatch.setattr(pussr, "_req", fake_req)
        monkeypatch.setattr(pvs, "_req", fake_req)

        ok = pussr._sync_us_from_gamelog_lines(
            "http://eng",
            ["COUP ATTEMPT"],
            bridge.summary(),
            modal_card_id=card_id,
            modal_mode="coup",
            modal_country_id=country_id,
            modal_die=die,
            live_defcon=2,
        )
        assert ok is True
        s = bridge.summary()
        assert bool(s.get("is_terminal")) is False
        assert s["defcon"] == 2
        assert s["decision_player"] == "USSR"

    _run_case(turn=6, card_id=57, country_id=79, die=3)  # #57 ABM Treaty -> Brazil
    _run_case(turn=8, card_id=90, country_id=57, die=4)  # #90 Glasnost -> Zaire


def test_match14_che_gamelog_strips_ussr_event_coup_before_us_ops():
    """Match 14 T9 AR6 regression: #107 Che Game Log contains USSR's `Event:Che Coup(3Ops):`
    lines alongside US's `PlaceInfluence(3Ops):`. _strip_che_ussr_event_lines must remove ONLY
    USSR's Event:Che Coup block in both Ops-First and Event-First log orders."""
    from scripts import play_ussr_vs_steam_ai as pussr

    ops_first = [
        "Che",
        "PlaceInfluence(3Ops):",
        "US+1inAngola[1][0]",
        "US+1inPanama[6][4]",
        "Event:Che",
        "Coup(3Ops):",
        "Target:Panama",
        "USSRrolls1",
    ]
    cleaned, had_ev = pussr._strip_che_ussr_event_lines(ops_first)
    assert had_ev is True
    assert cleaned == ["Che", "PlaceInfluence(3Ops):", "US+1inAngola[1][0]", "US+1inPanama[6][4]"]

    event_first = [
        "Che",
        "Event:Che",
        "Coup(3Ops):",
        "Target:Costa Rica",
        "USSRrolls2",
        "PlaceInfluence(3Ops):",
        "US+1inAngola[1][0]",
    ]
    cleaned2, had_ev2 = pussr._strip_che_ussr_event_lines(event_first)
    assert had_ev2 is True
    assert cleaned2 == ["Che", "PlaceInfluence(3Ops):", "US+1inAngola[1][0]"]


def test_match15_coup_modal_ignores_left_card_rules_in_country_phrase(monkeypatch):
    """Match 15 T7 AR1 regression: when US plays #53 South African Unrest to Coup #74 Colombia
    (non-battleground) at DEFCON 2, left-half card body text ('adds 2 Influence in South Africa')
    must NOT match bare `in <Country>` before right-hand 'Colombia' (preventing a phantom DEFCON-1
    battleground coup on South Africa and mis-matching card #29 East European Unrest)."""
    from scripts import play_ussr_vs_steam_ai as pussr

    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    monkeypatch.setattr(
        pussr,
        "ocr_roi",
        lambda _p, _f, _roi: [
            ("South African Unrest", 0.96, (0.36, 0.30)),
            ("The USSR either adds 2 Influence in South Africa", 0.94, (0.36, 0.45)),
            ("Result Summary", 0.98, (0.72, 0.24)),
            ("Military Coup", 0.98, (0.72, 0.29)),
            ("Colombia", 0.97, (0.72, 0.35)),
            ("SUCCESS", 0.97, (0.72, 0.48)),
        ],
    )
    monkeypatch.setattr(pussr, "count_playdek_die_pips", lambda _f, **kw: 3)

    kind, _lines, cid, country_id, d1, d2 = pussr._inspect_modal(object(), frame, turn=7, extra_excluded_ids=set())
    assert kind == "coup_result"
    assert cid == 53
    assert country_id == 74
    assert d1 == 3


def test_match15_our_man_in_tehran_substep_commits_pass_instead_of_refusing_108(monkeypatch):
    """Match 15 T6 Headline regression: when shadow is already in #108 Our Man in Tehran's
    deck-discard substep (resolving_card_id=108) and Headline Game Log re-parses #108,
    _sync_us_from_gamelog_lines must commit CONFIRM_DONE/PASS instead of refusing #108 5 times."""
    from scripts import play_ussr_vs_steam_ai as pussr
    from scripts import play_vs_steam_ai as pvs

    committed: list[int] = []

    def fake_req(url: str, body=None, method="POST"):
        if url.endswith("/summary"):
            if committed:
                return {"turn": 6, "ar": 1, "phase": "ACTION_ROUND", "decision_player": "USSR", "decision_type": "SELECT_CARD", "resolving_card_id": 0, "ussr_hand": [], "history": []}
            return {"turn": 6, "ar": 0, "phase": "HEADLINE", "decision_player": "US", "decision_type": "SELECT_CARD", "resolving_card_id": 108, "ussr_hand": [], "history": []}
        if url.endswith("/legal_actions"):
            return {
                "actions": [
                    {"ui_intent": "select_card", "target_card_id": 8, "flat_action_id": 7, "action_name": "SelectCard #8"},
                    {"ui_intent": "confirm_done", "flat_action_id": 208, "action_name": "CONFIRM_DONE / PASS"},
                ]
            }
        if url.endswith("/commit_action"):
            committed.append(int(body["flat_action_id"]))
            return {"record": {"action_name": "CONFIRM_DONE / PASS", "vp": -10, "defcon": 5}}
        raise AssertionError(f"Unexpected RPC {url}")

    monkeypatch.setattr(pussr, "_req", fake_req)
    monkeypatch.setattr(pvs, "_req", fake_req)

    ok = pussr._sync_us_from_gamelog_lines(
        "http://eng",
        ["SoutheastAsiaScoring*&OurManin Tehran*", "USSRHeadlinesSoutheastAsia", "USHeadlinesOurManinTehran*"],
        fake_req("http://eng/summary"),
    )
    assert ok is True
    assert committed == [208]


def test_match15_us_modal_country_prioritizes_right_panel_over_left_card_rules():
    """Match 15 mirror into US driver: right-panel Coup target ('Colombia' #74) must win over
    left-half card rules text ('South Africa' in #53 South African Unrest)."""
    from scripts import play_vs_steam_ai as pvs

    boxes = [
        ("South African Unrest", 0.96, (0.36, 0.30)),
        ("South Africa", 0.94, (0.38, 0.44)),
        ("Result Summary", 0.98, (0.72, 0.24)),
        ("Colombia", 0.97, (0.72, 0.35)),
        ("SUCCESS", 0.97, (0.72, 0.48)),
    ]
    assert pvs._match_modal_target_country_from_boxes(boxes) == 74


def test_match15_us_phantom_drain_prefers_pass_on_optional_select_card(monkeypatch):
    """Match 15 T7 HL (#77 Ask Not) & T6 HL (#108 Tehran) regression: phantom drain on optional
    SELECT_CARD must pick CONFIRM_DONE / PASS instead of discarding US hand/deck cards."""
    from scripts import play_vs_steam_ai as pvs

    def fake_req(url: str, body=None, method="POST"):
        assert url.endswith("/legal_actions")
        return {
            "actions": [
                {"ui_intent": "select_card", "target_card_id": 7, "flat_action_id": 6, "action_name": "SelectCard #7"},
                {"ui_intent": "confirm_done", "flat_action_id": 208, "action_name": "CONFIRM_DONE / PASS"},
            ]
        }

    monkeypatch.setattr(pvs, "_req", fake_req)
    prop = {"ui_intent": "select_card", "target_card_id": 7, "flat_action_id": 6, "action_name": "SelectCard #7"}
    chosen = pvs._select_phantom_drain_action("http://eng", {"decision_type": "SELECT_CARD", "resolving_card_id": 77}, prop)
    assert chosen is not None
    assert chosen["flat_action_id"] == 208


def test_match16_forced_sole_confirm_done_commits_on_commit_your_decision(monkeypatch):
    """Match 16 T3 Headline (#29 East European Unrest) regression: when USSR only has influence in
    2 Eastern European countries, ts_engine's ONLY legal action after 2 clicks is CONFIRM_DONE / PASS (208),
    while Playdek shows 'Commit Your Decision'. _maybe_commit_forced_pass must commit 208 automatically,
    and must NOT commit when multiple legal actions still exist."""
    from scripts import play_vs_steam_ai as pvs

    committed: list[int] = []
    legal_payload = {"actions": [{"ui_intent": "confirm_done", "flat_action_id": 208, "action_name": "CONFIRM_DONE / PASS"}]}

    def fake_req(url: str, body=None, method="POST"):
        if url.endswith("/legal_actions"):
            return legal_payload
        if url.endswith("/commit_action"):
            committed.append(int(body["flat_action_id"]))
            return {"record": {"action_name": "CONFIRM_DONE / PASS", "vp": -5, "defcon": 3}}
        raise AssertionError(url)

    monkeypatch.setattr(pvs, "_req", fake_req)
    sh = {"decision_player": "US", "decision_type": "POINT_NODE", "resolving_card_id": 29, "is_terminal": False, "waiting_for_die": None}
    rec = pvs._maybe_commit_forced_pass("http://eng", sh, my_side="US")
    assert rec is not None
    assert committed == [208]

    # When other legal actions exist, MUST NOT auto-pass!
    legal_payload = {
        "actions": [
            {"ui_intent": "country", "target_country_id": 18, "flat_action_id": 18, "action_name": "PointNode #18"},
            {"ui_intent": "confirm_done", "flat_action_id": 208, "action_name": "CONFIRM_DONE / PASS"},
        ]
    }
    rec2 = pvs._maybe_commit_forced_pass("http://eng", sh, my_side="US")
    assert rec2 is None
    assert committed == [208]


def test_match16_detect_camera_offset_ignores_spain_portugal_when_europe_dimmed():
    """Match 16 T3 Headline (#30 Decolonization) regression: on a 1600x900 16:9 frame where
    the Europe ribbon at y=0.22 is dimmed while Spain/Portugal's purple box at x=[0.362..0.388],
    y=[0.28..0.31] stays saturated, detect_camera_offset must stay left of Spain/Portugal and
    track the real Europe ribbon at y=0.22 (dy~0, NOT dy=+0.074)."""
    from alpha_struggle.steam_bridge.playdek_ui import detect_camera_offset

    frame = np.full((900, 1600, 3), (125, 118, 108), dtype=np.uint8)  # pale muted ocean
    # Dimmed Europe banner ribbon at x=[0.315..0.362], y=[0.212..0.228] (BGR saturated blue/red)
    frame[int(0.212 * 900) : int(0.228 * 900), int(0.315 * 1600) : int(0.358 * 1600)] = (145, 70, 55)
    # Brighter Spain/Portugal purple box at x=[0.362..0.388], y=[0.280..0.315]
    frame[int(0.280 * 900) : int(0.315 * 900), int(0.362 * 1600) : int(0.388 * 1600)] = (210, 80, 180)

    dx, dy = detect_camera_offset(frame)
    assert abs(dy) < 0.015
    assert abs(dx) < 0.025


def test_match17_aldrich_ames_filter_rejects_map_region_banners_and_centers_card():
    """Match 17 T9 AR7 regression: during #98 Aldrich Ames 'Discard a Card from Opponent Hand',
    _filter_revealed_opp_hand_cards must reject exposed map banners ('South America' -> #81 with
    green map background / no 'Scoring' word), reject #6/#98, keep genuine white-face revealed
    US cards (#102 Iran-Iraq War*), and aim click_norm at the true bbox center."""
    from scripts import play_ussr_vs_steam_ai as pussr

    frame = np.full((900, 1600, 3), (75, 130, 85), dtype=np.uint8)  # green South America map
    # Paint genuine white Playdek card face for #102 Iran-Iraq War* at [0.478..0.566, 0.561..0.641]
    frame[int(0.555 * 900) : int(0.665 * 900), int(0.475 * 1600) : int(0.570 * 1600)] = (242, 242, 242)

    raw_cards = [
        {
            "card_id": 81,
            "name": "South America Scoring",
            "ocr_text": "South America",
            "click_norm": [0.2732, 0.6394],
            "bbox_norm": [0.2519, 0.5833, 0.2944, 0.5944],
        },
        {
            "card_id": 98,
            "name": "Aldrich Ames Remix",
            "ocr_text": "ALDRICH AMES REMIX*",
            "click_norm": [0.718, 0.720],
            "bbox_norm": [0.68, 0.68, 0.75, 0.76],
        },
        {
            "card_id": 102,
            "name": "Iran-Iraq War",
            "ocr_text": "IRAN-IRAQ WAR* 2",
            "click_norm": [0.5222, 0.6861],
            "bbox_norm": [0.4781, 0.5611, 0.5663, 0.6411],
        },
    ]
    kept = pussr._filter_revealed_opp_hand_cards(frame, raw_cards)
    assert len(kept) == 1
    assert kept[0]["card_id"] == 102
    assert abs(kept[0]["click_norm"][0] - 0.5222) < 0.005
    assert abs(kept[0]["click_norm"][1] - 0.6011) < 0.005


def test_match18_revealed_headline_scoring_banner_beats_south_african_unrest(monkeypatch):
    """Match 18 T10 Headline regression: when top-left revealed US Headline shows
    'MAY NOT BE HELD / SOUTH / AMERICA' (with 'SCORING' clipped at the bottom edge),
    _detect_revealed_headline_pair must resolve #81 South America Scoring FIRST and
    NEVER fuzzy-match #53 South African Unrest."""
    from scripts import play_ussr_vs_steam_ai as pussr

    frame = np.zeros((900, 1600, 3), dtype=np.uint8)

    def fake_ocr(_p, _f, roi):
        if roi == [0.095, 0.04, 0.19, 0.17]:
            return [
                ("MAY NOT BE HELD", 0.98, (0.14, 0.06)),
                ("SOUTH", 0.97, (0.14, 0.09)),
                ("AMERICA", 0.97, (0.14, 0.12)),
            ]
        return []

    monkeypatch.setattr(pussr, "ocr_roi", fake_ocr)
    us_cid, ussr_cid = pussr._detect_revealed_headline_pair(object(), frame, turn=10, known_ussr_cid=47)
    assert us_cid == 81
    assert ussr_cid == 47


def test_match18_how_i_learned_branch_never_picks_setdefcon_1(monkeypatch):
    """Match 18 T6 Headline regression: when US plays #46 How I Learned to Stop Worrying
    (CHOOSE_BRANCH with SetDEFCON 1..5), _sync_us_from_gamelog_lines must pick live_defcon
    (and NEVER blind-fallback to SetDEFCON 1!)."""
    from scripts import play_ussr_vs_steam_ai as pussr
    from scripts import play_vs_steam_ai as pvs

    committed: list[int] = []

    def fake_req(url: str, body=None, method="POST"):
        if url.endswith("/summary"):
            if committed:
                return {"turn": 6, "ar": 1, "phase": "ACTION_ROUND", "decision_player": "USSR", "decision_type": "SELECT_CARD", "resolving_card_id": 0, "ussr_hand": [], "history": [], "defcon": 2}
            return {"turn": 6, "ar": 0, "phase": "HEADLINE", "decision_player": "US", "decision_type": "CHOOSE_BRANCH", "resolving_card_id": 46, "ussr_hand": [], "history": [], "defcon": 3}
        if url.endswith("/legal_actions"):
            return {
                "actions": [
                    {"ui_intent": "defcon", "semantic_button": "defcon_1", "flat_action_id": 201, "action_name": "SetDEFCON 1"},
                    {"ui_intent": "defcon", "semantic_button": "defcon_2", "flat_action_id": 202, "action_name": "SetDEFCON 2"},
                    {"ui_intent": "defcon", "semantic_button": "defcon_3", "flat_action_id": 203, "action_name": "SetDEFCON 3"},
                ]
            }
        if url.endswith("/commit_action"):
            committed.append(int(body["flat_action_id"]))
            return {"record": {"action_name": "SetDEFCON 2", "vp": -4, "defcon": 2}}
        return {"ok": True}

    monkeypatch.setattr(pussr, "_req", fake_req)
    monkeypatch.setattr(pvs, "_req", fake_req)

    ok = pussr._sync_us_from_gamelog_lines(
        "http://eng",
        ["ABMTreaty&HowILearnedToStopWorrying", "USHeadlinesHowILearnedToStopWorrying*"],
        fake_req("http://eng/summary"),
        live_defcon=2,
    )
    assert ok is True
    assert committed == [202]


def test_match19_war_modal_reads_victory_defeat_from_right_panel_ignoring_card_body(monkeypatch):
    """Match 19 T3 (#24) & T5 (#36) regression: left-half card text contains 'Victory Points' and
    'no effect', which used to set both has_vic and has_def to True and fall back to a miscounted
    die=2 on US War victories. _inspect_modal must check the right-hand Result panel (cx >= 0.54)
    first and strip 'Victory Points'."""
    from scripts import play_ussr_vs_steam_ai as pussr

    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    monkeypatch.setattr(pussr, "count_playdek_die_pips", lambda _f, **kw: 2)
    monkeypatch.setattr(
        pussr,
        "ocr_roi",
        lambda _p, _f, _roi: [
            ("Brush War", 0.98, (0.36, 0.28)),
            ("Gain 1 Victory Point; otherwise no effect.", 0.95, (0.36, 0.45)),
            ("Result Summary", 0.98, (0.72, 0.24)),
            ("Brush War", 0.98, (0.72, 0.29)),
            ("Brazil", 0.97, (0.72, 0.35)),
            ("SUCCESS", 0.98, (0.72, 0.48)),
        ],
    )
    kind, _lines, cid, country_id, d1, _d2 = pussr._inspect_modal(object(), frame, turn=5, extra_excluded_ids=set())
    assert kind == "war_result"
    assert cid == 36
    assert country_id == 79
    assert d1 == 6





def test_match16_model_align_headline_never_picks_scoring_card_as_low_ops_fallback(monkeypatch):
    """Match 16 T6 Headline regression: when US plays #49 Missile Envy and USSR's Headline card
    is unreadable, ModelAlign HEADLINE low-Ops fallback must prefer non-Scoring cards (e.g. #12 1-Op)
    over 0-Op Scoring cards (#2 Europe Scoring) so shadow never triggers a phantom +6 VP swing."""
    from scripts import play_vs_steam_ai as pvs

    committed: list[int] = []

    def fake_req(url: str, body=None, method="POST"):
        if url.endswith("/legal_actions"):
            return {
                "actions": [
                    {"ui_intent": "select_card", "target_card_id": 2, "flat_action_id": 1, "action_name": "SelectCard #2 (Europe Scoring)"},
                    {"ui_intent": "select_card", "target_card_id": 12, "flat_action_id": 11, "action_name": "SelectCard #12 (Romanian Abdication)"},
                ]
            }
        if url.endswith("/commit_action"):
            committed.append(int(body["flat_action_id"]))
            return {"record": {"action_name": "SelectCard #12", "vp": 2, "defcon": 3}}
        if url.endswith("/summary"):
            return {"turn": 6, "ar": 0, "phase": "HEADLINE", "decision_player": "US", "decision_type": "POINT_NODE", "resolving_card_id": 23, "us_hand": [], "history": []}
        raise AssertionError(url)

    monkeypatch.setattr(pvs, "_req", fake_req)
    monkeypatch.setattr(pvs, "ocr_roi", lambda *_a, **_kw: [])
    monkeypatch.setattr(pvs, "read_floating_event_card", lambda *_a, **_kw: None)
    monkeypatch.setattr(pvs, "_read_grain_sales_stolen_card", lambda *_a, **_kw: None)
    monkeypatch.setattr(pvs, "has_center_card_preview", lambda _f: True)

    sh = {
        "turn": 6,
        "ar": 0,
        "phase": "HEADLINE",
        "decision_player": "USSR",
        "decision_type": "SELECT_CARD",
        "us_hand": [],
        "ussr_hand": [{"id": 2}, {"id": 12}],
        "history": [{"side": "US", "action_name": "SelectCard #49 (Missile Envy)"}],
    }
    ok = pvs._align_shadow_to_us_event("http://hud", "http://eng", object(), np.zeros((10, 10, 3), dtype=np.uint8), [], {"turn": 6, "ar": 0}, sh)
    assert ok is True
    assert committed == [11]


def test_match17_has_center_card_preview_detects_upper_right_missile_envy_popup():
    """Match 17 T7 Headline regression: Missile Envy #49 stolen card preview (#57 ABM Treaty)
    renders upper-right-offset at x=[0.495..0.70], y=[0.095..0.555]. has_center_card_preview
    must detect it while returning False on a dark/normal map background."""
    from alpha_struggle.steam_bridge.playdek_ui import has_center_card_preview

    bg = np.full((900, 1440, 3), (90, 95, 100), dtype=np.uint8)
    assert has_center_card_preview(bg) is False

    frame = bg.copy()
    # White upper-right card popup (x=[0.495..0.70], y=[0.095..0.555])
    frame[int(0.095 * 900) : int(0.555 * 900), int(0.495 * 1440) : int(0.70 * 1440)] = (238, 238, 238)
    assert has_center_card_preview(frame) is True


def test_match17_star_wars_copy_button_matches_event_confirm_card():
    """Match 17 T8 AR1 (#85 Star Wars) regression: Playdek's right confirmation button for
    Star Wars discard-pile selection is 'Copy <Card>' (e.g. 'Copy ABM Treaty')."""
    from alpha_struggle.steam_bridge.playdek_ui import match_event_choice_button

    btn = match_event_choice_button([("Copy ABM Treaty", 0.99, [0.865, 0.420])], "event_confirm_card")
    assert btn is not None
    assert btn[0] == "Copy ABM Treaty"


def test_video_recorder_uses_compact_hud_stream_when_macos_disk_low(monkeypatch, tmp_path):
    """When macOS free disk is below min_free_gb_for_native_sc (25 GiB) and hud_url is given,
    SteamGameRecorder must skip 15GB+ native screencapture .mov and record compact HUD-stream MP4."""
    from collections import namedtuple
    import shutil
    from alpha_struggle.steam_bridge import video_recorder as vr

    DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])
    monkeypatch.setattr(vr.sys, "platform", "darwin")
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: DiskUsage(100 * 1024**3, 89 * 1024**3, 11 * 1024**3))

    out_mp4 = tmp_path / "compact_test.mp4"
    rec = vr.SteamGameRecorder(out_mp4, fps=5.0, hud_url="http://127.0.0.1:8770", log_fn=lambda _m: None)
    assert rec._try_start_macos_screencapture() is False
    assert rec._use_hud_stream is True
    assert rec.output_path.suffix == ".mp4"


def test_match19_impossible_defcon2_coup_backs_out_via_undo_arrow(monkeypatch):
    """Match 19 T4 AR3 regression: at DEFCON 2 when zero safe non-battleground USSR targets exist,
    _resolve_unexpected_coup_or_realign must NEVER click a battleground and must click Playdek's
    left blue Undo arrow (0.032, 0.420) to cancel Coup Attempt cleanly instead of looping forever."""
    from scripts import play_vs_steam_ai as pvs

    clicks: list[tuple[float, float, str]] = []
    frame = np.zeros((900, 1440, 3), dtype=np.uint8)

    def fake_req(url: str, body=None, method="POST"):
        if url.endswith("/api/click_norm"):
            clicks.append((float(body["nx"]), float(body["ny"]), str(body["label"])))
            return {"ok": True}
        raise AssertionError(url)

    monkeypatch.setattr(pvs, "_req", fake_req)
    monkeypatch.setattr(pvs, "_capture_raw", lambda _u: frame)
    monkeypatch.setattr(pvs, "detect_camera_dy", lambda _f: 0.0)
    monkeypatch.setattr(pvs, "find_glowing_countries", lambda _f, _c, cam_dy=0.0: [70, 77, 79])  # only BGs glowing!
    monkeypatch.setattr(pvs, "ocr_roi", lambda _p, _f, _r: [("Select Coup Country", 0.99, [0.5, 0.1])])
    monkeypatch.setattr(pvs, "_has_colored_continue_btn", lambda _f: False)
    monkeypatch.setattr(pvs.time, "sleep", lambda _s: None)

    ok = pvs._resolve_unexpected_coup_or_realign(
        "http://hud",
        object(),
        {"70": [0.18, 0.49], "77": [0.23, 0.50], "79": [0.30, 0.62], "56": [0.45, 0.55]},
        initial_frame=frame,
        top_flat="ussrar3usselectcoupcountry",
        cur_defcon=2,
    )
    assert ok is True
    # Must NEVER click any battleground (70, 77, 79) and MUST finish with Undo arrow (0.032, 0.420)!
    assert all("Panama" not in lbl and "Venezuela" not in lbl and "Brazil" not in lbl for _, _, lbl in clicks)
    assert clicks[-1][:2] == (0.032, 0.42)


def test_match19_war_event_preview_with_victory_points_is_classified_as_preview():
    """Match 19 T3 AR2 (#24 Indo-Pakistani War) & T5 AR2 (#36 Brush War) regression:
    Playdek's War Event Result Preview panel prints 'Result Preview' alongside rules text like
    'Victory on 4-6' / '+2 Victory Points'. _classify_us_die_panel must return 'preview' (NEVER
    'result' -> fake die=6 before rolling!)."""
    from scripts import play_vs_steam_ai as pvs

    assert (
        pvs._classify_us_die_panel(
            ["Result Preview", "Indo-Pakistani War", "Target: Pakistan", "Victory on 4-6", "+2 Victory Points"],
            top_txt="ar2:us",
        )
        == "preview"
    )
    assert (
        pvs._classify_us_die_panel(
            ["Result Summary", "Indo-Pakistani War", "Target: Pakistan", "DEFEAT"],
            top_txt="ar2:us",
        )
        == "result"
    )
    assert (
        pvs._classify_us_die_panel(
            ["Result Summary", "Brush War", "Target: Brazil", "VICTORY", "+1 Victory Point"],
            top_txt="ar2:us",
        )
        == "result"
    )


def test_match18_ussr_headline_confirm_and_retry_guards():
    """Match-13 & Match-18 Headline timeout regression:
    1. OCR-garbled 'Select a Card to Headline' (e.g. 'headline cy celeeta garada') must NEVER count as
       confirmed past headline selection (`_is_confirmed_past_headline_select` == False) and MUST match
       `_looks_like_headline_card_select` == True.
    2. Resetting `pending_ussr_hl_cid` on unconfirmed Headline MUST also reset `pending_ussr_hl_turn = -1`.
    3. PlayMode waits==6 preview clear must NOT reset waits=0 (keeps waits>=12 live re-import reachable).
    4. US `gamelog_miss_waits` must be tracked separately from opponent-thinking `waits`.
    """
    from pathlib import Path
    from scripts import play_ussr_vs_steam_ai as pussr

    # 1. Garbled & literal Headline selection bars must NOT confirm, and MUST trigger retry detection
    assert pussr._is_confirmed_past_headline_select("headlinecyceleetagarada") is False
    assert pussr._is_confirmed_past_headline_select("headline51selectacardtoheadline5rbenclx3") is False
    assert pussr._looks_like_headline_card_select("headlinecyceleetagarada") is True
    assert pussr._looks_like_headline_card_select("headline51selectacardtoheadline5rbenclx3") is True

    # Positive post-Headline states MUST confirm and NOT trigger card-select retry
    assert pussr._is_confirmed_past_headline_select("headlinewaitingforopponenttodecide") is True
    assert pussr._is_confirmed_past_headline_select("headline51place2influence") is True
    assert pussr._looks_like_headline_card_select("headlinewaitingforopponenttodecide") is False
    assert pussr._looks_like_headline_card_select("headline51place2influence") is False

    # 2 & 3. Structural guard assertions in play_ussr_vs_steam_ai.py
    ussr_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "pending_ussr_hl_cid = None\n                pending_ussr_hl_turn = -1" in ussr_src
    assert "if waits == 6 and (has_center_card_preview(frame) or has_modal_confirm_circle(frame)):" in ussr_src

    # 4. Separate gamelog_miss_waits counter in play_vs_steam_ai.py
    us_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "if gamelog_miss_waits >= 60:" in us_src


def test_match20_abm_treaty_headline_coup_falls_through_and_defcon1_guard(monkeypatch):
    """Match-20 T4 Headline & T4 AR1 DEFCON-1 suicide regression:
    1. When USSR Headlines #57 ABM Treaty (which grants SELECT_OP_MODE) and US observes the
       resulting coup_result modal (card=#57, country=#59 Angola, die=2), _sync_ussr_from_gamelog_lines
       MUST fall through Case A -> Case B and commit Mode=coup, PointNode #59, and Roll COUP: 2
       (dropping DEFCON 4 -> 3 instead of leaving shadow at DEFCON 4!).
    2. Both US and USSR Pre-Coup-Target DEFCON-1 guards must block battleground coups whenever
       DEFCON <= 2 (not only when shadow.defcon > 2) and Undo via (0.032, 0.420).
    """
    from pathlib import Path
    from scripts import play_vs_steam_ai as pvs

    state = {
        "phase": "HEADLINE",
        "turn": 4,
        "ar": 0,
        "decision_player": "USSR",
        "decision_type": "SELECT_CARD",
        "resolving_card_id": 0,
        "defcon": 3,
        "vp": 5,
        "us_hand": [{"id": 63}],
        "ussr_hand": [{"id": 57}],
        "waiting_for_die": None,
        "is_terminal": False,
        "history": [{"side": "US", "action_name": "SelectCard #63 (Colonial Rear Guards)"}],
    }
    committed: list[str] = []

    def fake_req(url: str, payload=None, **_kwargs):
        if url.endswith("/summary"):
            return dict(state)
        if url.endswith("/ensure_card_in_hand"):
            return {"ok": True}
        if url.endswith("/legal_actions"):
            dt = state["decision_type"]
            if dt == "SELECT_CARD":
                return {"actions": [{"flat_action_id": 100, "ui_intent": "select_card", "target_card_id": 57, "action_name": "SelectCard #57 (ABM Treaty)"}]}
            if dt == "SELECT_OP_MODE":
                return {
                    "actions": [
                        {"flat_action_id": 201, "ui_intent": "op_mode", "semantic_button": "op_mode_influence", "action_name": "OpMode: INFLUENCE"},
                        {"flat_action_id": 202, "ui_intent": "op_mode", "semantic_button": "op_mode_coup", "action_name": "OpMode: COUP"},
                    ]
                }
            if dt == "POINT_NODE":
                return {"actions": [{"flat_action_id": 359, "ui_intent": "country", "target_country_id": 59, "action_name": "PointNode #59 (Angola)"}]}
            return {"actions": []}
        if url.endswith("/commit_action"):
            fid = int(payload["flat_action_id"])
            if fid == 100:
                committed.append("SelectCard #57")
                state["defcon"] = 4
                state["decision_type"] = "SELECT_OP_MODE"
                state["resolving_card_id"] = 57
                return {"record": {"action_name": "SelectCard #57 (ABM Treaty)", "vp": 5, "defcon": 4}}
            if fid == 202:
                committed.append("OpMode: COUP")
                state["decision_type"] = "POINT_NODE"
                return {"record": {"action_name": "OpMode: COUP", "vp": 5, "defcon": 4}}
            if fid == 359:
                committed.append("PointNode #59 (Angola)")
                state["decision_type"] = "WAIT_DIE"
                state["waiting_for_die"] = {"actor": "USSR", "roll_type": "COUP", "needs_two_dice": False}
                return {"record": {"action_name": "PointNode #59 (Angola)", "vp": 5, "defcon": 4}}
        if url.endswith("/commit_die_roll"):
            committed.append(f"Roll COUP: {payload['roller_die']}")
            state["defcon"] = 3
            state["waiting_for_die"] = None
            state["decision_player"] = "US"
            state["decision_type"] = "POINT_NODE"
            state["resolving_card_id"] = 63
            return {"record": {"action_name": f"Roll COUP: {payload['roller_die']}", "vp": 5, "defcon": 3}}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", fake_req)
    ok = pvs._sync_ussr_from_gamelog_lines(
        "http://fake",
        ["Result Summary", "ABM Treaty", "Angola"],
        dict(state),
        modal_card_id=57,
        modal_mode="coup",
        modal_country_id=59,
        modal_die=2,
        live_defcon=3,
    )
    assert ok is True
    assert committed == ["SelectCard #57", "OpMode: COUP", "PointNode #59 (Angola)", "Roll COUP: 2"]
    assert state["defcon"] == 3

    us_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    ussr_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "Undo DEFCON-2 Battleground Coup" in us_src
    assert "Undo DEFCON-2 Battleground Coup" in ussr_src
    assert "_us_has_nuclear_subs" in us_src
    assert "NUCLEAR_SUBS_ACTIVE" in us_src


def test_match21_wide_us_modal_circle_beats_narrow_soviet_preview_icon():
    """Match-21 T1 AR2 (CIA Created Coup North Korea) regression:
    A wide Coup Result Preview modal has the real US blue Roll Die circle at (0.964, 0.420) AND
    crimson/gold Soviet '3' outcome icons right at narrow_x (~0.796, 0.420). `_detect_modal_confirm_circle`
    MUST prefer the wide right-edge US circle (0.964, 0.420) over a narrow crimson/gold hit!
    """
    import numpy as np
    from alpha_struggle.steam_bridge.playdek_ui import find_modal_confirm_xy

    # Build a 1280x2048 (16:10) synthetic dimmed modal frame:
    # - Dimmed backdrop (gray ~50) so strong_backdrop_dimmed=True
    # - Wide right-edge (0.964, 0.420): blue US circle + white die icon
    # - Narrow (0.796, 0.420): bright red/gold Soviet '3' icon from Result Preview
    h, w = 1280, 2048
    frame = np.full((h, w, 3), 50, dtype=np.uint8)
    # Paint bright red/gold Soviet icon at narrow_x (~0.796, 0.420)
    nx_c, ny_c = int(0.796 * w), int(0.420 * h)
    frame[ny_c - 65 : ny_c + 65, nx_c - 60 : nx_c + 60] = (20, 30, 210)  # BGR crimson
    frame[ny_c - 30 : ny_c + 30, nx_c - 25 : nx_c + 25] = (30, 215, 245)  # BGR gold
    # Paint US blue confirm circle + white center at wide right-edge (0.964, 0.420)
    wx_c, wy_c = int(0.964 * w), int(0.420 * h)
    frame[wy_c - 55 : wy_c + 55, wx_c - 55 : wx_c + 55] = (210, 120, 20)  # BGR blue
    frame[wy_c - 22 : wy_c + 22, wx_c - 22 : wx_c + 22] = (240, 240, 240)  # BGR white

    mx, my = find_modal_confirm_xy(frame)
    assert mx >= 0.94 and abs(my - 0.420) < 0.01




def test_perceptor_roi_cache_tolerates_jpeg_jitter_and_misses_on_digit_change():
    """ScreenPerceptor.ocr_roi & ocr_crop_cached must hit cache across minor JPEG/DirectX jitter
    (saving ~0.4-1.5s per loop on Windows DirectML) while immediately missing on real text changes."""
    from alpha_struggle.steam_bridge.perception import ScreenPerceptor

    p = ScreenPerceptor()
    calls = {"n": 0}

    def fake_ocr(img, use_cls=False):
        calls["n"] += 1
        return [([[[2, 2], [40, 2], [40, 18], [2, 18]], f"CALL{calls['n']}", 0.99])], None

    p._ocr = fake_ocr

    f1 = np.full((100, 200, 3), 40, dtype=np.uint8)
    f1[20:40, 40:80] = 220
    r1 = p.ocr_roi(f1, [0.1, 0.1, 0.9, 0.9])
    assert calls["n"] == 1 and r1[0].text == "CALL1"

    # ±1 intensity JPEG jitter -> MUST hit cache (0 extra OCR calls!)
    f_jit = np.clip(f1.astype(np.int16) + 1, 0, 255).astype(np.uint8)
    r2 = p.ocr_roi(f_jit, [0.1, 0.1, 0.9, 0.9])
    assert calls["n"] == 1 and r2[0].text == "CALL1"

    # Real glyph/digit change (small 12x10 white patch flips dark) -> MUST miss cache!
    f_chg = f1.copy()
    f_chg[22:34, 42:52] = 40
    r3 = p.ocr_roi(f_chg, [0.1, 0.1, 0.9, 0.9])
    assert calls["n"] == 2 and r3[0].text == "CALL2"

    # Same guarantee for ocr_crop_cached (used by vp48 / turn48 in read_top_hud)
    c1 = np.full((60, 80, 3), 30, dtype=np.uint8)
    c1[10:40, 20:50] = 230
    p.ocr_crop_cached(c1, tag="vp48")
    assert calls["n"] == 3
    p.ocr_crop_cached(np.clip(c1.astype(np.int16) + 1, 0, 255).astype(np.uint8), tag="vp48")
    assert calls["n"] == 3
    c_chg = c1.copy()
    c_chg[12:24, 24:36] = 30
    p.ocr_crop_cached(c_chg, tag="vp48")
    assert calls["n"] == 4


def test_tile_slot_cache_tolerates_jpeg_jitter_and_misses_on_digit_change():
    """_ocr_tile_digit with slot_key=(cid, side) must reuse cached value across JPEG/H.264 noise
    while strictly re-OCR'ing when a country's influence digit actually changes."""
    from scripts import import_steam_state as iss

    iss._TILE_DIGIT_CACHE.clear()
    iss._TILE_SLOT_CACHE.clear()

    calls = {"n": 0}

    class FakeOCR:
        _enable_tile_cache = True

        def __call__(self, img, use_det=True, use_cls=False, use_rec=True):
            calls["n"] += 1
            if not use_det:
                return [(str(calls["n"] + 1), 0.99)], None
            return [([[[0, 0], [10, 0], [10, 10], [0, 10]], str(calls["n"] + 1), 0.99])], None

    class FakePerceptor:
        def __init__(self):
            self.ocr = FakeOCR()

        def _get_ocr(self):
            return self.ocr

    p = FakePerceptor()
    # Controlled USSR crimson tile (red bg, yellow glyph stroke in middle)
    patch1 = np.full((22, 24, 3), (30, 40, 200), dtype=np.uint8)
    patch1[6:16, 9:15] = (30, 230, 240)

    v1 = iss._ocr_tile_digit(p, patch1, "USSR", is_controlled=True, slot_key=(14, "USSR"))
    assert v1 == 2 and calls["n"] == 1

    # ±2 JPEG jitter on the same country tile -> cache hit (0 extra OCR calls!)
    patch_jit = np.clip(patch1.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    v2 = iss._ocr_tile_digit(p, patch_jit, "USSR", is_controlled=True, slot_key=(14, "USSR"))
    assert v2 == 2 and calls["n"] == 1

    # Real digit change (new glyph pixels) -> cache miss & fresh OCR!
    patch_new = np.full((22, 24, 3), (30, 40, 200), dtype=np.uint8)
    patch_new[5:17, 6:18] = (30, 230, 240)
    patch_new[8:14, 9:15] = (30, 40, 200)
    v3 = iss._ocr_tile_digit(p, patch_new, "USSR", is_controlled=True, slot_key=(14, "USSR"))
    assert v3 == 3 and calls["n"] == 2


def test_read_latest_us_gamelog_skips_scroll_on_short_popup(monkeypatch):
    """Short US Game Log popups (top_y > 0.74 and < 6 lines) must NOT perform a redundant
    drag-scroll + second OCR pass, saving ~1.1s on every standard US AR."""
    from scripts import play_ussr_vs_steam_ai as pussr

    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    drags: list[str] = []
    monkeypatch.setattr(pussr, "_capture_raw", lambda _u: frame)
    monkeypatch.setattr(pussr, "_req", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(pussr, "_drag_norm", lambda *_a, **kw: drags.append(str(kw.get("label", ""))) or True)
    monkeypatch.setattr(pussr, "_ensure_gamelog_popups_closed", lambda *_a, **_kw: frame)
    monkeypatch.setattr(pussr, "_find_opened_gamelog_popup_xspan", lambda _f, _tx: (0.40, 0.62))
    monkeypatch.setattr(pussr, "_find_gamelog_popup_top_y", lambda _f, _x0, _x1: 0.80)
    monkeypatch.setattr(pussr.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        pussr,
        "ocr_roi",
        lambda _p, _f, roi: (
            [("Turn 2, US AR 1", 0.99, [0.51, 0.96])]
            if roi[1] >= 0.90
            else [("Marshall Plan*", 0.99, [0.51, 0.84]), ("Place Influence (4 Ops):", 0.99, [0.51, 0.87]), ("US +2 in France [2][0]", 0.99, [0.51, 0.90])]
        ),
    )

    lines = pussr._read_latest_us_gamelog("http://hud", object(), frame, turn=2, ar=1)
    assert any("France" in ln for ln in lines)
    assert drags == [], f"Short popup should not drag-scroll, got drags={drags}"


def test_match21_inspect_modal_prioritizes_left_card_title_over_right_war_or_coup_target(monkeypatch):
    """Match 21 T1 AR2 (#26 CIA Created couping North Korea -> false #11 Korean War) &
    T6 AR2 (#36 Brush War targeting Pakistan -> false #24 Indo-Pakistani War) regression:
    _inspect_modal must scan the left card panel (cx <= 0.56) first and reject target country
    names on war_result modals as well as coup_result modals."""
    from scripts import play_ussr_vs_steam_ai as pussr

    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    monkeypatch.setattr(pussr, "count_playdek_die_pips", lambda _f, **kw: 6)

    # 1. T6 AR2: #36 Brush War targeting Pakistan (right panel has 'Pakistan' BEFORE left card 'Brush War')
    monkeypatch.setattr(
        pussr,
        "ocr_roi",
        lambda _p, _f, _roi: [
            ("Result Summary", 0.98, (0.72, 0.22)),
            ("Pakistan", 0.98, (0.72, 0.28)),
            ("VICTORY", 0.98, (0.72, 0.42)),
            ("MID WAR", 0.95, (0.36, 0.20)),
            ("BRUSH WAR", 0.99, (0.36, 0.36)),
        ],
    )
    kind, _lns, cid, country_id, d1, _d2 = pussr._inspect_modal(object(), frame, turn=6, extra_excluded_ids=set())
    assert kind == "war_result"
    assert cid == 36
    assert country_id == 32
    assert d1 == 6

    # 2. T1 AR2: #26 CIA Created couping North Korea (right panel has 'North Korea' BEFORE left card 'CIA CREATED*')
    monkeypatch.setattr(
        pussr,
        "ocr_roi",
        lambda _p, _f, _roi: [
            ("Result Summary", 0.98, (0.72, 0.22)),
            ("Military Coup", 0.98, (0.72, 0.27)),
            ("North Korea", 0.98, (0.72, 0.33)),
            ("SUCCESS", 0.98, (0.72, 0.45)),
            ("EARLY WAR", 0.95, (0.36, 0.20)),
            ("CIA CREATED*", 0.99, (0.36, 0.36)),
        ],
    )
    kind2, _lns2, cid2, country_id2, d1_2, _d2_2 = pussr._inspect_modal(object(), frame, turn=1, extra_excluded_ids=set())
    assert kind2 == "coup_result"
    assert cid2 == 26
    assert country_id2 == 43
    assert d1_2 == 6


def test_match21_eot_us_gamelog_uses_retries_3():
    """Match 21 T1-T4 AR6/AR7 regression: End-of-Turn Banner Continue must call _read_latest_us_gamelog
    with retries>=3 so the bottom Game Log bar scrolls right to expose US AR6/AR7 before collapsing."""
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "_read_latest_us_gamelog(hud_url, perceptor, frame, eot_b_key[0], eot_b_key[1], retries=3)" in src


def test_match22_us_fallback_avoids_five_year_plan_and_ussr_resyncs_missing_scoring(monkeypatch):
    """Match 22 T4 regression:
    1. `_sync_us_from_gamelog_lines` fallback MUST avoid #5 Five Year Plan (which randomly discards
       a real Scoring card from USSR's shadow hand!) when safer non-scoring cards exist.
    2. USSR SELECT_CARD must check for live Scoring cards missing from shadow['ussr_hand'] and re-sync."""
    from pathlib import Path
    from scripts import play_ussr_vs_steam_ai as pussr
    from scripts import play_vs_steam_ai as pvs

    committed: list[int] = []

    def fake_req(url: str, body=None, method="POST"):
        if url.endswith("/legal_actions"):
            return {
                "actions": [
                    {"flat_action_id": 5, "ui_intent": "select_card", "target_card_id": 5, "action_name": "SelectCard #5 (Five Year Plan)"},
                    {"flat_action_id": 23, "ui_intent": "select_card", "target_card_id": 23, "action_name": "SelectCard #23 (Marshall Plan)"},
                ]
            }
        if url.endswith("/commit_action"):
            committed.append(int(body["flat_action_id"]))
            return {"record": {"action_name": f"SelectCard #{body['flat_action_id']}", "vp": -10, "defcon": 3}}
        if url.endswith("/summary"):
            dp = "USSR" if committed else "US"
            return {"turn": 4, "ar": 0, "phase": "HEADLINE", "decision_player": dp, "decision_type": "SELECT_CARD", "resolving_card_id": 0}
        raise AssertionError(url)

    monkeypatch.setattr(pussr, "_req", fake_req)
    monkeypatch.setattr(pvs, "_req", fake_req)
    sh = {"turn": 4, "ar": 0, "phase": "HEADLINE", "decision_player": "US", "decision_type": "SELECT_CARD", "resolving_card_id": 0, "ussr_hand": []}
    pussr._sync_us_from_gamelog_lines("http://eng", ["unreadable"], sh, allow_card_fallback=True)
    assert committed == [23], f"Expected safe fallback #23 (Marshall Plan), not #5 (Five Year Plan), got {committed}"

    src = (Path(__file__).resolve().parents[1] / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "missing_scoring = live_scoring - shadow_ussr_ids" in src


def test_match23_dimmed_europe_coup_overlay_rejects_jitter_while_preserving_real_pan():
    """Match 23 T3 AR1 regression: during DEFCON<=3 'Select Coup Country', Playdek dims the Europe
    ribbon (sm_max ~0.16..0.24) so only its top purple edge survives thresholding, creating a bogus
    dy=-0.0189 shift that missed Lebanon (#21) by 17px. detect_camera_offset must return (0.0, 0.0)
    on dimmed small-offset jitter (sm_max < 0.28 and |dy| < 0.035) while still tracking real pans."""
    from pathlib import Path
    from alpha_struggle.steam_bridge.playdek_ui import detect_camera_offset

    h, w = 900, 1600
    # 1. Dimmed Europe ribbon shifted slightly up (y=0.201 vs ref 0.220 -> dy=-0.019, sm_max ~0.18)
    frame_dim = np.full((h, w, 3), (120, 115, 110), dtype=np.uint8)
    # Paint a thin, partially saturated bar (~20% of strip width) at y=0.201 so sm_max ~0.18 (<0.28)
    y_dim = int(0.201 * h)
    frame_dim[y_dim - 5 : y_dim + 6, int(0.320 * w) : int(0.340 * w)] = (170, 50, 90)
    assert detect_camera_offset(frame_dim) == (0.0, 0.0)

    # 2. Genuine Nordics pan (+0.085) even with dimmed ribbon (|dy| >= 0.035) -> STILL tracked!
    frame_pan = np.full((h, w, 3), (120, 115, 110), dtype=np.uint8)
    y_pan = int(0.305 * h)
    frame_pan[y_pan - 5 : y_pan + 6, int(0.320 * w) : int(0.340 * w)] = (170, 50, 90)
    _dx_p, dy_p = detect_camera_offset(frame_pan)
    assert abs(dy_p - 0.085) < 0.015

    # 3. Structural check: USSR missed Coup/Realign/War retry exists in both die-wait and Waiting-on-US-AI
    src = (Path(__file__).resolve().parents[1] / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "Missed USSR {rtype} target click" in src
    assert "Missed USSR Coup/Realign/War click" in src


def test_marathon_hardening_fragmented_mp4_trap_escape_and_eot_gamelog():
    """Marathon hardening regressions (Matches 14-23 audit):
    1. SteamWindowRecorder must use fragmented MP4 flags (`+frag_keyframe+empty_moov+default_base_moof`)
       so recordings remain playable even if interrupted mid-match (no `moov atom not found`).
    2. `play_ussr_vs_steam_ai.py` must use `gl_retries = 3` on End-of-Turn / late ARs, resolve
       Bear Trap `TRAP_ESCAPE` via live active-effect icon at `waits == 2`, and skip Pre-AR board
       scans while the Bear Trap discard box covers the center map."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    rec_src = (root / "scripts" / "record_steam_match.py").read_text(encoding="utf-8")
    assert "+frag_keyframe+empty_moov+default_base_moof" in rec_src

    ussr_src = (root / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert 'gl_retries = 3 if ("endofturn" in top_flat or target_ar >= 5) else 2' in ussr_src
    assert "USSR Bear Trap outcome synced via live icon" in ussr_src
    assert "not bear_trap_overlay_open" in ussr_src


def test_match25_late_war_stall_recovery_guards():
    """Zero-blind-fallback USSR live loop guards (superseding Match 25 heuristic fallbacks):
    1. Missed USSR influence click retries ONLY the exact glowing model target `retry_cid` (never `glow_inf[0]`).
    2. Headline/US-AR unaligned USSR prompts (`Cambridge Five`, `Aldrich Ames`, `doubleinfluence` map)
       refuse blind clicks and pause cleanly rather than bypassing AlphaStruggle.
    3. Missile Envy (#49) never blindly clicks `clean_me[0]` on tied highest-Op cards.
    4. Unreadable US Game Log re-imports live Steam state instead of inventing a fake US card (`allow_card_fallback=True`).
    5. USSR remove-US events (#7, #28, #56, #88, #99) verify live US > 0 on Steam before clicking."""
    from pathlib import Path

    ussr_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    live_src = ussr_src[ussr_src.index("def run_ussr_vs_steam_ai("):]
    for forbidden in (
        "pick_me = clean_me[0]",
        "allow_card_fallback=True",
        "Recovering Headline Aldrich Ames (#98) discard",
        "Recovering skipped Aldrich Ames (#98) discard",
        "Recovering Headline Cambridge Five (#104)",
        "Recovering fizzled Cambridge Five (#104",
        "Recovering skipped Cambridge Five (#104",
        "Recovering Headline USSR map prompt",
        "Recovering US-AR USSR map prompt",
    ):
        assert forbidden not in live_src, f"Blind fallback `{forbidden}` still present in run_ussr_vs_steam_ai!"
    assert "if retry_cid is not None and retry_cid in glow_inf" in live_src
    assert "Refusing blind Missile Envy pick among" in live_src
    assert "burst_rcid in (7, 28, 56, 88, 99)" in live_src
    assert "has 0 US influence on Steam" in live_src


def test_match26_atomic_ar_scoring_confirm_and_event_burst_spacing():
    """Match 26 T2 AR4 & Match 25 T9 AR3 regressions:
    1. USSR AR Scoring Card clicks must verify the right-hand Scoring confirmation button appeared
       BEFORE committing shadow (`did NOT open confirm button -> retrying without committing shadow!`).
    2. Multi-country Event PointNode bursts (`burst > 0 and burst_rcid != 0`, e.g. #95 Debt Crisis)
       must pause 0.32s between distinct country clicks so Playdek chip animations never swallow click #2."""
    from pathlib import Path

    ussr_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "did NOT open confirm button -> retrying without committing shadow!" in ussr_src
    assert "elif burst > 0 and burst_rcid != 0:" in ussr_src


def test_find_pulsing_countries_isolates_dark_controlled_target_and_ignores_static_white_tiles():
    """Match 25 T9 AR3 (#95 Latin American Debt Crisis) video-audit regression:
    Single-frame `find_glowing_countries` false-positives on static white uncontrolled tiles
    (e.g. West Germany 7/5, Egypt 2/3) while missing solid-red pulsing controlled targets (Brazil 0/12).
    Multi-frame `find_pulsing_countries` must detect ONLY the pulsing country (#79 Brazil) and ignore
    all static white-tile countries."""
    from alpha_struggle.steam_bridge.playdek_ui import find_pulsing_countries

    h, w = 900, 1600
    countries = {
        "7": [0.438, 0.177],   # West Germany (static bright white uncontrolled tile — NOT legal!)
        "79": [0.323, 0.622],  # Brazil (dark solid-red controlled tile pulsing — LEGAL!)
    }
    f1 = np.full((h, w, 3), (110, 110, 110), dtype=np.uint8)
    # Paint static bright white tiles on West Germany (same in f1, f2, f3)
    wx, wy = int(0.438 * w), int(0.177 * h)
    f1[wy - 15 : wy + 15, wx - 25 : wx + 25] = (240, 240, 240)
    # Paint solid dark red controlled tile on Brazil
    bx, by = int(0.323 * w), int(0.622 * h)
    f1[by - 15 : by + 15, bx - 25 : bx + 25] = (30, 40, 180)

    f2 = f1.copy()
    # Pulse Brazil's highlight brighter by +28 on f2 (West Germany stays static!)
    f2[by - 15 : by + 15, bx - 25 : bx + 25] = (58, 70, 215)
    f3 = f1.copy()

    hits = find_pulsing_countries([f1, f2, f3], countries)
    assert hits == [79], f"Expected ONLY pulsing Brazil (#79), got {hits}"


def test_match28_trap_modal_scoring_card_drag_and_safe_preview_dismiss():
    """Match 28 T4 AR7 (Bear Trap + #81 South America Scoring) video-audit regression:
    1. Both USSR (`play_ussr_vs_steam_ai.py`) and US (`play_vs_steam_ai.py`) handle Scoring cards while
       Bear Trap / Quagmire modal is open (drag to target box first, fallback collapse tab 0.157/0.422 + click,
       never committing shadow until Steam confirms).
    2. Neither script blindly commits an AR Scoring card when `sc_hit is None` while the card is still in hand.
    3. Preview dismissal over a Bear Trap modal clicks safe top-right margin (0.880, 0.165), NEVER (0.500, 0.450)."""
    ussr_src = Path("scripts/play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    us_src = Path("scripts/play_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "if is_trap_modal and want_cid in SCORING_CARD_IDS:" in ussr_src
    assert "Collapse Bear Trap Modal" in ussr_src
    assert "Dismiss Preview Safe Margin" in ussr_src
    assert "if sc_hit is None and waits < 3:" not in ussr_src
    assert "if is_trap_modal and target_cid in SCORING_CARD_IDS:" in us_src
    assert "Collapse Quagmire Modal" in us_src
    assert "if sc_hit is None and waits < 3:" not in us_src


def test_match32_ussr_disconnect_relaunch_hand_deal_banner_and_late_gamelog_scroll():
    """Match 32 USSR video/log audit regressions:
    1. When `accept_online_invite` fails on Playdek's blank parchment screen after 'Network Connection Lost',
       `play_ussr_vs_steam_ai.py` relaunches Twilight Struggle and retries reconnect instead of spinning.
    2. Turn hand-deal wait clicks 'Banner Continue' and waits up to 20 polls so T8 leftover cards never
       overwrite T9's real 9-card Headline hand.
    3. South African Unrest (#53) Choose Effect wait exits fast (3 polls) when Steam is already on
       'playyouractionround'.
    4. Late War (turn >= 7) bottom Game Log scroll drags twice per attempt to reach the rightmost entry."""
    ussr_src = Path("scripts/play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "relaunching Twilight Struggle client!" in ussr_src
    assert "steam://rungameid/406290" in ussr_src
    assert "Banner Continue Before Deal" in ussr_src
    assert "if waits < 20:" in ussr_src
    assert '"playyouractionround" in top_flat' in ussr_src
    assert "n_drags = 2 if int(turn) >= 7 else 1" in ussr_src


def test_match33_star_wars_secondary_event_sync():
    """Match 33 T8 AR4 regression: when US plays #85 Star Wars and triggers a secondary discard-pile event
    (e.g. 'Event:TheVoiceofAmerica' -> #74), USSR shadow sync must parse and commit that exact discard-pile
    card instead of falling back to legal[0] (#17 De Gaulle)."""
    ussr_src = Path("scripts/play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert 'int(sh_sw.get("resolving_card_id") or 0) == 85' in ussr_src
    assert "US StarWars DiscardEvent #" in ussr_src
    assert 'if summary.get("decision_type") == "SELECT_OP_MODE" and want_mode == "event":' in ussr_src


def test_match35_ussr_headline_floating_card_desync_alignment():
    """Match 35 T6 Headline (#49 Missile Envy -> US gave #73 Shuttle Diplomacy) regression:
    When Steam is still in HEADLINE with an active USSR floating-card prompt ('Place 2 More Influence' /
    'Select Use For Operations') while shadow drifted to AR1 SELECT_CARD or US, USSR must read the real
    floating card via `read_floating_event_card`, click Undo if mid-placement, and align shadow to `fc_id`
    so AlphaStruggle itself plays all exact Ops (zero blind heuristics)."""
    ussr_src = Path("scripts/play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "Headline floating-card desync detected" in ussr_src
    assert "Undo Headline Floating Ops" in ussr_src
    assert "USSR Headline Floating Card #" in ussr_src


def test_match36_ussr_second_headline_set_defcon_handoff_after_us_voa():
    """Match 36 T6 Headline (#74 VOA vs #46 How I Learned to Stop Worrying) regression:
    When US finishes a multi-step first Headline (e.g. #74 VOA `POINT_NODE`) and Playdek advances
    straight to USSR's second Headline `SET DEFCON` modal (with no 'waitingforopponent'), USSR must
    drain US's finished Headline substeps immediately so AlphaStruggle resolves `SET_DEFCON`."""
    ussr_src = Path("scripts/play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "USSR 2nd Headline prompt active" in ussr_src
    assert '"setdefcon", "setthedefcon", "defconstatus", "howilearned"' in ussr_src


def test_match23_us_hardening_mirrors_and_sigterm_recorder_finalization():
    """Verify US-side hardening mirrors + clean SIGTERM MP4 moov-atom finalization:
    1. launch_steam_ai.py installs a SIGTERM handler that raises KeyboardInterrupt so `recorder.stop()`
       always runs (preventing `moov atom not found` on paused recordings), and separates per-game logs
       when `--games > 1`.
    2. play_vs_steam_ai.py mirrors d717bdd missed US Coup/War/Realign target click retry, mirrors afff63d
       missing US scoring card tray resync, and self-heals missing PlayMode buttons via live re-import.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    launch_src = (root / "scripts" / "launch_steam_ai.py").read_text(encoding="utf-8")
    assert "signal.signal(signal.SIGTERM, _on_sigterm)" in launch_src
    assert 'f"{log_path.stem}_g{game_idx}{log_path.suffix}"' in launch_src

    us_src = (root / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "Missed US {rtype} target click" in us_src
    assert "missing_scoring_us = live_scoring_us - shadow_us_ids" in us_src
    assert "self-healing via import_live_steam_state!" in us_src
    assert "_wait_limit = 240 if _is_opp_wait else 24" in us_src


def test_match24_nuclear_test_ban_vs_nuclear_subs_and_phantom_effect_clearing(monkeypatch):
    """Match-24 T4 AR1 DEFCON-1 regression:
    1. Bare line-1 OCR 'NUCLEAR' from wrapped 'NUCLEAR\\nTEST BAN' (#34) MUST NOT match #41 Nuclear Subs;
       2-line _match_card_from_ocr_boxes(['NUCLEAR', 'TEST BAN']) MUST resolve cleanly to #34 Nuclear Test Ban.
    2. Even when live icon tray signatures haven't changed (`cur_sigs == last_effect_sigs`),
       `_sync_active_effect_icons` MUST NOT short-circuit when shadow holds phantom `NUCLEAR_SUBS_ACTIVE`
       while #41 is absent from the live tray — it must call `/sync_active_effects` to clear it immediately!
    """
    import numpy as np
    from alpha_struggle.steam_bridge.perception import match_card_title
    from scripts import play_vs_steam_ai as pvs

    assert match_card_title("NUCLEAR", min_score=0.68) is None
    assert match_card_title("LATIN AMERICAN", min_score=0.68) is None
    m_ntb = pvs._match_card_from_ocr_boxes([("NUCLEAR", 0.95, [0.2, 0.3]), ("TEST BAN", 0.95, [0.2, 0.34])])
    assert m_ntb is not None and m_ntb[0] == 34
    m_ns = pvs._match_card_from_ocr_boxes([("NUCLEAR SUBS", 0.95, [0.2, 0.3])])
    assert m_ns is not None and m_ns[0] == 41

    synced_payloads: list[dict] = []
    monkeypatch.setattr(pvs, "has_center_card_preview", lambda _f: False)
    monkeypatch.setattr(pvs, "has_modal_confirm_circle", lambda _f: False)
    monkeypatch.setattr(pvs, "_has_colored_continue_btn", lambda _f: False)
    monkeypatch.setattr(pvs, "detect_active_effect_icon_slots", lambda _f: [])
    monkeypatch.setattr(pvs, "ocr_roi", lambda *_a, **_k: [])
    monkeypatch.setattr(
        pvs,
        "_req",
        lambda url, payload=None, **_k: (
            synced_payloads.append(payload) or {"added": [], "cleared": ["NUCLEAR_SUBS_ACTIVE"]}
            if url.endswith("/sync_active_effects")
            else {"ok": True}
        ),
    )

    pvs._sync_active_effect_icons(
        "http://hud",
        "http://eng",
        None,
        np.zeros((200, 320, 3), dtype=np.uint8),
        icon_cache={},
        last_effect_sigs=[],
        shadow={"active_effects": ["NUCLEAR_SUBS_ACTIVE"], "history": []},
    )
    assert len(synced_payloads) == 1
    assert synced_payloads[0]["active_card_ids"] == []
    assert synced_payloads[0]["clear_missing"] is True


def test_match25_summit_actor_none_two_dice_opp_die_guard():
    """Match-25 T6 Headline HTTP 500 regression:
    When `waiting_for_die` has `actor == 'NONE'` AND `needs_two_dice == True` (e.g. `#45 Summit`),
    `play_vs_steam_ai.py` must pass `opp_die = 1` (never `0` which throws HTTP 500 in ts_engine),
    and `ModelAlign HEADLINE` must sort `#45 Summit` / `#20 Olympic Games` / `#49 Missile Envy` /
    `#103 Defectors` behind harmless low-Ops cards."""
    from pathlib import Path

    us_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    assert '{"roller_die": 1, "opp_die": 1 if w_die.get("needs_two_dice") else 0}' in us_src
    assert "int(a[\"target_card_id\"]) in (10, 20, 45, 49, 95, 103)" in us_src
    # Match-25 T9 AR3 regression: check game_over before PlayMode/EventChoice abort breaks!
    assert "scr_pm = classify_playdek_screen(full_lines_pm)" in us_src
    assert "scr_ec = classify_playdek_screen(full_lines_ec)" in us_src


def test_match25_26_us_recording_bug_fixes(monkeypatch):
    """Comprehensive regressions from M24-M26 video & log audit:
    1. _sync_live_hud_scalars blocks 2-frame same-sign >=6 VP jumps (M25 T9 AR3 -8 -> -1 -> -8 popup bounce)
       AND blocks pre-reveal HEADLINE SELECT_CARD DEFCON drops (M25 T9 cleanup 3 -> 2 -> 3 bounce).
    2. Zero-3-Op #95 Latin American Debt Crisis (under Purge) & USSR #10 Blockade click 'Do Not Discard'
       cleanly while preserving shadow on USSR rcid=95 (NEVER prematurely draining USSR's event via
       `_align_shadow_to_us_event`).
    3. US-side mirrors of 0f96e81 & 8f394b6: atomic AR Scoring confirmation, 0.32s event-burst click spacing,
       glowing-target Missed US Influence Click self-heal, and Pacific Ocean x=0.08 full-scan drags."""
    from pathlib import Path
    from scripts import play_vs_steam_ai as pvs

    # 1a. Same-sign >=6 VP jump (-8 -> -1) must require 4 consecutive agreeing frames
    pvs._PENDING_VP_JUMP = None
    pvs._PENDING_VP_JUMP_COUNT = 0
    pvs._PENDING_DEFCON_JUMP = None
    synced: list[dict] = []

    def _fake_req(url: str, body=None, method="POST"):
        if url.endswith("/sync_scalars"):
            synced.append(dict(body))
            return {"changed": body}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req)
    sh_ar = {
        "decision_player": "US",
        "decision_type": "SELECT_CARD",
        "waiting_for_die": None,
        "resolving_card_id": 0,
        "vp": -8,
        "defcon": 2,
        "turn": 9,
        "phase": "ACTION_ROUND",
    }
    hud_bounce = {"vp": -1, "defcon": 2, "turn": 9, "ar": 3, "active_side": "US", "is_headline": False}
    for _ in range(3):
        pvs._sync_live_hud_scalars("http://eng", hud_bounce, sh_ar)
    assert synced == [], f"3-frame same-sign -8 -> -1 bounce must be rejected, got {synced}"
    pvs._sync_live_hud_scalars("http://eng", hud_bounce, sh_ar)
    assert synced == [{"vp": -1}]

    # 1b. Pre-reveal HEADLINE SELECT_CARD must NOT drop DEFCON 3 -> 2 during Turn Cleanup Banner Continue
    synced.clear()
    pvs._PENDING_VP_JUMP = None
    pvs._PENDING_VP_JUMP_COUNT = 0
    pvs._PENDING_DEFCON_JUMP = None
    sh_hl = {
        "decision_player": "US",
        "decision_type": "SELECT_CARD",
        "waiting_for_die": None,
        "resolving_card_id": 0,
        "vp": -8,
        "defcon": 3,
        "turn": 9,
        "phase": "HEADLINE",
    }
    hud_hl_cleanup = {"vp": -8, "defcon": 2, "turn": 9, "ar": 0, "active_side": "US", "is_headline": True}
    pvs._sync_live_hud_scalars("http://eng", hud_hl_cleanup, sh_hl)
    assert synced == [], f"Pre-reveal HEADLINE SELECT_CARD must not drop DEFCON 3->2, got {synced}"

    # 2 & 3. Verify structural guards in play_vs_steam_ai.py & import_steam_state.py
    root = Path(__file__).resolve().parents[1]
    us_src = (root / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    imp_src = (root / "scripts" / "import_steam_state.py").read_text(encoding="utf-8")
    assert 'int(shadow.get("resolving_card_id") or 0) == 95' in us_src
    assert "_is_zero_3op_ussr_handoff =" in us_src
    assert "US AR Scoring Card #{target_cid} click at" in us_src
    assert "did NOT open confirm button -> retrying without committing shadow!" in us_src
    assert "elif burst > 0 and burst_rcid != 0:" in us_src
    assert "Missed US influence click (" in us_src
    assert "drag_x = 0.08" in imp_src


def test_us_quagmire_modal_accepts_playdek_bear_trap_title():
    """Playdek renders 'BEAR TRAP' in the header of US's interactive Quagmire modal
    ('BEAR TRAP' + 'Drag card to target field to attempt to break trap. Scoring cards ignore trap.').
    play_vs_steam_ai.py must NOT reject `is_trap_modal` when 'beartrap' appears in `trap_hdr`!"""
    from pathlib import Path

    us_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    assert '"beartrap" not in trap_hdr' not in us_src
    assert '("breaktrap", "dragcardtotarget", "scoringcardsignore", "quagmire")' in us_src


def test_main_menu_classified_when_play_offline_tooltip_covers_text():
    """Hovering PLAY OFFLINE on Main Menu pops up 'Play an offline game against the computer.'
    over the word OFFLINE ('PLAY OF...'). classify_playdek_screen must still return 'main_menu'."""
    from alpha_struggle.steam_bridge.playdek_menu import classify_playdek_screen

    lines = [
        "TWILIGHT STRUGGLE",
        "The Cold War, 1945 - 1989",
        "PLAY OF",
        "Play an offline game against the computer.",
        "PLAY ONLINE",
        "SETTINGS",
        "PLAYDEK NEWSLETTER",
        "EXIT",
    ]
    assert classify_playdek_screen(lines) == "main_menu"


def test_match27_junta_stage1_coup_replay_and_panned_edge_1op_guard():
    """Match 27 T5 Headline / T5 AR1 regression:
    1. When USSR headlines #47 Junta and its `coup_result` modal arrives while shadow is at Stage 0
       (`POINT_NODE` +2 inf), `_sync_ussr_from_gamelog_lines` must continue into Stage 1
       (`SELECT_OP_MODE` -> `PostStage0 Mode=coup` -> `PostStage0 Country #cid` -> `Roll COUP`)
       instead of stopping after Stage 0 and leaving Argentina un-couped & DEFCON un-dropped!
    2. When US pans to a clipped edge country (e.g. Argentina #82) with 1 Op remaining (`prev_rem == 1`),
       verify live tile influence before clicking so USSR-controlled 2-Op countries sync & re-query model."""
    from pathlib import Path

    us_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    assert 'f"PostStage0 Mode={post_s0_mode}"' in us_src
    assert 'f"PostStage0 Country #{post_s0_cid}"' in us_src
    assert "_is_place_inf_edge =" in us_src
    assert "is USSR-controlled on Steam (" in us_src
    assert "Re-clicking dropped model target #" in us_src


def test_network_connection_lost_classification_and_auto_reconnect():
    """Match 29 T1 AR2 regression: Playdek's 'WARNING / Network Connection Lost. / OK' modal must be
    classified as 'network_lost' and auto-reconnected by both US and USSR drivers instead of stalling."""
    from pathlib import Path
    from alpha_struggle.steam_bridge.playdek_menu import classify_playdek_screen

    assert classify_playdek_screen(["WARNING", "Network Connection Lost.", "OK"]) == "network_lost"
    root = Path(__file__).resolve().parents[1]
    assert 'if scr_kind == "network_lost":' in (root / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    assert 'if scr == "network_lost":' in (root / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert 'if scr == "network_lost":' in (root / "alpha_struggle" / "steam_bridge" / "playdek_menu.py").read_text(encoding="utf-8")


def test_has_glowing_right_circle_rejects_monochrome_white_effect_popup():
    """Match 29 T1 AR2 regression: an unclosed right-edge Red Scare/Purge white card popup
    covering [0.84..0.99, 0.23..0.58] (bright_frac ~0.73, sat_frac ~0.03) must NOT trigger
    `_has_glowing_right_circle` (which caused a 247% CPU tight loop skipping 'Waiting for Player')."""
    from scripts.auto_play_steam import _has_glowing_right_circle

    white_popup = np.full((640, 1024, 3), 240, dtype=np.uint8)
    assert _has_glowing_right_circle(white_popup) is False

    # A real glowing blue Commit circle (~25% bright halo + saturated blue center) must return True
    commit_frame = np.full((640, 1024, 3), (40, 40, 40), dtype=np.uint8)
    commit_frame[int(0.39 * 640) : int(0.45 * 640), int(0.94 * 1024) : int(0.98 * 1024)] = (255, 180, 30)
    commit_frame[int(0.38 * 640) : int(0.40 * 640), int(0.94 * 1024) : int(0.98 * 1024)] = (245, 245, 245)
    assert _has_glowing_right_circle(commit_frame) is True


def test_match30_missile_envy_model_give_handoff_and_forced_card_import():
    """Match 30 T7 Headline / T7 AR1 regression:
    1. When Playdek asks 'Select Card to Give' for USSR's #49 Missile Envy, play_vs_steam_ai.py MUST
       align shadow via `_align_shadow_to_us_event(..., ev_cid_hint=49)` FIRST so AlphaStruggle chooses
       among tied highest-Op cards (e.g. #59 Flower Power 100% vs #23 Marshall Plan 0%) instead of
       blindly clicking the leftmost 4-Op card!
    2. `ShadowEngineBridge.import_board_state(..., forced_card_id=49, forced_card_player='US')` must
       restrict legal actions strictly to #49 Missile Envy (and preserve it across re-imports)."""
    from pathlib import Path
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge

    root = Path(__file__).resolve().parents[1]
    us_src = (root / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "ev_cid_hint=49" in us_src
    assert 'forced_card_id=_force_me_cid' in us_src

    ckpt = root / "runs" / "h100_v7" / "best.pt"
    if not ckpt.exists():
        ckpt = root / "runs" / "h100_v3" / "swa_u14600_u16000.pt"
    if ckpt.exists():
        se = ShadowEngineBridge(checkpoint_path=str(ckpt), device="cpu")
        se.import_board_state({
            "turn": 7, "ar": 1, "phase": "ACTION_ROUND", "decision_player": "US",
            "vp": -11, "defcon": 2,
            "us_hand": [21, 59, 49, 29, 19],
            "ussr_hand_count": 7,
            "countries": {"7": [5, 1], "10": [4, 0]},
            "forced_card_id": 49, "forced_card_player": "US",
            "preserve_existing": False,
        })
        legal_cids = [a.get("target_card_id") for a in se.legal_actions()]
        assert legal_cids == [49], f"Expected ONLY forced #49 Missile Envy legal, got {legal_cids}"


def test_match31_missile_envy_prefers_live_floating_card_and_no_blind_floating_fallback():
    """Match 31 T4 Headline regression:
    1. When US headlines #49 Missile Envy and USSR gives #50 'We Will Bury You' (shown live in the
       lower-right floating dock with 'Select Use For Operations'), `_align_shadow_to_us_event` MUST
       prioritize `read_floating_event_card(perceptor, frame)` over any stale cached `pre_stolen_cid_hint`
       (which previously injected #29 East European Unrest!) and reject US-side cards on 'foroperations'.
    2. Unaligned floating cards MUST NOT invoke `_resolve_unexpected_floating_card` (which blindly dumped
       4 Ops into South Africa #63 -> South Africa 5!)."""
    from pathlib import Path

    us_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    assert '_for_ops_only = "foroperations" in top_me_flat' in us_src
    assert "Refusing blind heuristic fallback on unaligned floating card" in us_src
    assert "_resolve_unexpected_floating_ops(hud_url, perceptor, countries, fx, fy)" not in us_src


def test_zero_blind_heuristic_fallbacks_in_us_live_loop():
    """Verify ZERO blind heuristic gameplay fallbacks remain inside `run_vs_steam_ai`:
    No calls to `_resolve_unexpected_floating_ops`, `_resolve_unexpected_map_prompt`,
    `_resolve_unexpected_discard_prompt`, `_resolve_unexpected_coup_or_realign`,
    `_handle_unexpected_choice_modal`, or hardcoded PlayMode `fallback_order`."""
    from pathlib import Path

    us_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    idx_main = us_src.index("def run_vs_steam_ai(")
    live_loop_src = us_src[idx_main:]
    for forbidden in (
        "_resolve_unexpected_floating_ops(",
        "_resolve_unexpected_map_prompt(",
        "_resolve_unexpected_discard_prompt(",
        "_resolve_unexpected_coup_or_realign(",
        "_handle_unexpected_choice_modal(",
        "fallback_order = (",
    ):
        assert forbidden not in live_loop_src, f"Blind heuristic `{forbidden}` still called in run_vs_steam_ai!"
    assert "taking model's next-ranked legal mode" in live_loop_src
    assert "ev_cid_hint=45" in live_loop_src


def test_match32_pointnode_burst_breaks_on_resolving_card_change():
    """Match 32 T2 AR2 regression (#22 Independent Reds -> #106 NORAD):
    US PointNode burst loop must break whenever resolving_card_id, event_stage, phase, or ar
    changes so Playdek's 'Commit Your Decision' is clicked between back-to-back US map prompts."""
    from pathlib import Path

    us_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    ussr_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    for label, src in (("US", us_src), ("USSR", ussr_src)):
        assert "!= burst_rcid" in src, f"{label} PointNode burst missing resolving_card_id break!"
        assert "!= burst_stage" in src, f"{label} PointNode burst missing event_stage break!"
        assert "!= burst_phase" in src, f"{label} PointNode burst missing phase break!"
        assert "!= burst_ar" in src, f"{label} PointNode burst missing ar break!"


def test_match32_resolve_import_turn_confirms_one_turn_rollback_and_caps_turn10():
    """Match 32 T8 AR7 -> T9 -> T10 regression:
    - Shadow floor_turn is capped at 10 (phantom terminal T11 never clamps real T10 up to 11).
    - A 1-turn rollback confirmed across 2 live HUD frames (e.g. T8 AR7 empty-hand while shadow
      prematurely advanced to T9) is accepted instead of shifting the entire next turn by +1.
    - Wild single-frame OCR misreads (e.g. T9 -> T1 or T7, or unconfirmed T9 -> T8) stay clamped."""
    from pathlib import Path
    from scripts.import_steam_state import _resolve_import_turn

    # 1) Phantom terminal T11 must NEVER clamp valid live T10 up to T11
    t, reason = _resolve_import_turn(10, floor_turn=11, allow_turn_regression=False)
    assert (t, reason) == (10, "direct")

    # 2) Match 32 T8 AR7: 2 consecutive live frames reading T8 confirm shadow overshot to T9
    t, reason = _resolve_import_turn(8, floor_turn=9, allow_turn_regression=False, confirm_turn_fn=lambda: 8)
    assert (t, reason) == (8, "confirmed_rollback")

    # 3) Single-frame blip (frame 1 reads 8, frame 2 reads 9) stays clamped at 9
    t, reason = _resolve_import_turn(8, floor_turn=9, allow_turn_regression=False, confirm_turn_fn=lambda: 9)
    assert (t, reason) == (9, "clamped")

    # 4) Wild OCR drop ('09' -> '1' or '7') is clamped immediately without calling confirm_turn_fn
    called = []
    t, reason = _resolve_import_turn(1, floor_turn=9, allow_turn_regression=False, confirm_turn_fn=lambda: called.append(1) or 1)
    assert (t, reason) == (9, "clamped") and not called

    # 5) Explicit allow_turn_regression=True always trusts live Turn (capped 1..10)
    t, reason = _resolve_import_turn(8, floor_turn=10, allow_turn_regression=True)
    assert (t, reason) == (8, "direct")

    # 6) Both US and USSR phantom-terminal recoveries pass allow_turn_regression=True
    root = Path(__file__).resolve().parents[1]
    us_src = (root / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    ussr_src = (root / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "import_live_steam_state(hud_url, engine_url, allow_turn_regression=True)" in us_src
    assert 'import_live_steam_state(hud_url, engine_url, allow_turn_regression=True, full_scan=False, my_side="USSR")' in ussr_src


def test_ussr_setup_reader_handles_human_4eg_5pol_0yugo_and_remove_ussr_guard(monkeypatch):
    """Regression for human USSR 4 EG / 5 Poland / 0 Yugoslavia Setup + #29 East European Unrest:
    1) USSR_EE_BASELINE includes Finland (#5: 1) and East Germany (#14: 3).
    2) read_ussr_setup_from_frame delegates to read_single_country_tile (never misreading header
       stability '3' on Poland/Hungary/Romania!) and accurately returns `[14, 15, 15, 15, 15, 15]`.
    3) play_vs_steam_ai has a live pre-click guard for #19/#29/#42 checking USSR > 0 on Steam."""
    import numpy as np
    from pathlib import Path
    import alpha_struggle.steam_bridge.playdek_menu as pm
    import scripts.import_steam_state as imp

    assert pm.USSR_EE_BASELINE == {5: 1, 14: 3}

    # Simulate Trevanian88's 4 EG / 5 Poland / 0 Yugoslavia opening
    fake_board = {5: (0, 1), 14: (0, 4), 15: (0, 5)}
    monkeypatch.setattr(imp, "detect_camera_offset", lambda frame: (0.0, 0.0))
    monkeypatch.setattr(imp, "read_single_country_tile", lambda perc, fr, nx, ny, cid: fake_board.get(int(cid), (0, 0)))

    countries_xy = {
        "5": [0.513, 0.047],   # Finland (clipped off-screen at ny < 0.095)
        "13": [0.447, 0.222],
        "14": [0.444, 0.131],  # E. Germany -> 4 (base 3 => +1)
        "15": [0.487, 0.131],  # Poland -> 5 (base 0 => +5)
        "16": [0.479, 0.177],
        "17": [0.489, 0.222],  # Hungary -> 0 (must NOT read stability 3!)
        "18": [0.478, 0.269],  # Yugoslavia -> 0
        "19": [0.529, 0.222],  # Romania -> 0 (must NOT read stability 3!)
        "20": [0.521, 0.269],
    }
    res = pm.read_ussr_setup_from_frame(None, np.zeros((100, 100, 3), dtype=np.uint8), countries_xy)
    assert res == [14, 15, 15, 15, 15, 15], f"Expected 4EG/5Pol/0Yugo, got {res}"

    us_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "in (19, 29, 42)" in us_src
    assert "has 0 USSR influence on Steam" in us_src


def test_missile_envy_headline_overshoot_never_blindly_picks_tied_card():
    """Trevanian88 T5 Headline (#67 Grain Sales + #49 Missile Envy at DEFCON=2) regression:
    1) `_align_shadow_to_us_event` with explicit `ev_cid_hint=49` must NOT reject when
       `hud['ar'] == 0 < shadow['ar'] == 1` (Headline overshoot after Grain Sales).
    2) `run_vs_steam_ai` must NEVER blindly pick `clean_me[0]` among >=2 tied highest-Op cards
       (which bypassed AlphaStruggle's 99.66% DEFCON-1 win pick `#50 We Will Bury You`!)."""
    from pathlib import Path

    us_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    # 1) Explicit ev_cid_hint bypasses hud.ar < shadow.ar guard
    assert 'if ev_cid_hint is None and (\n            hud.get("active_side") == "US"' in us_src
    # 2) Blind clean_me[0] pick is gone; tied cards >= 2 refuse blind pick and force model alignment
    assert "pick_me = clean_me[0]" not in us_src
    assert "Refusing blind Missile Envy pick among" in us_src
    assert "override_player=\"USSR\"" in us_src


def test_no_blind_discard_grain_sales_or_decline_banner_fallbacks():
    """Verify latent fallbacks #1 and #3 are completely eliminated from `run_vs_steam_ai`:
    - Discard-pile pick (#94 SALT / #91 Star Wars) uses model `top_candidates` only (no `_disc_rank`).
    - Grain Sales (#67) refuses blind `Return It` fallback when stolen card is unreadable.
    - Right-bottom `opt_hit` banner no longer blindly clicks `decline`/`nothanks`/`skip`/`no`/`cancel`."""
    from pathlib import Path

    us_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    live_src = us_src[us_src.index("def run_vs_steam_ai("):]
    for forbidden in (
        "def _disc_rank(",
        "Grain Sales Return It Fallback",
        '("endturn", "decline", "nothanks")',
        '("done", "skip", "pass", "cancel", "no", "finish")',
    ):
        assert forbidden not in live_src, f"Latent fallback `{forbidden}` still present in run_vs_steam_ai!"
    assert "taking model's next-ranked legal discard" in live_src
    assert "Refusing blind discard-pile pick" in live_src
    assert "refusing blind 'Return It' fallback" in live_src


def test_match33_tile_ocr_supports_influence_16_to_30():
    """Match 33 T4 Brush War on Italy (10/8 -> 0/18) regression:
    `_ocr_tile_digit` and `_ocr_bw_digit` previously rejected values > 15, causing Italy 0/18
    to read as None -> clamped to stability (0/2 or 3/5), tricking US into pouring Ops into Italy!"""
    import numpy as np
    from scripts.import_steam_state import _ocr_tile_digit, _ocr_bw_digit

    class _FakeOCR18:
        def __call__(self, img, use_det=True, use_cls=False, use_rec=True):
            if not use_det and use_rec:
                return ([["18", 0.9997]], [0.01])
            return ([[None, "18", 0.9997]], [0.01])

    class _FakePerc:
        def _get_ocr(self):
            return _FakeOCR18()

    # Synthetic controlled red tile with bright yellow center glyph so _tile_to_bw produces >=15 dark pixels
    patch = np.full((36, 38, 3), (30, 35, 190), dtype=np.uint8)
    patch[8:28, 10:28] = (20, 225, 240)
    assert _ocr_bw_digit(_FakeOCR18(), np.zeros((40, 40), dtype=np.uint8)) == 18
    assert _ocr_tile_digit(_FakePerc(), patch, "USSR", is_controlled=True) == 18


def test_match33_junta_headline_gamelog_replays_stage0_and_stage1_die(monkeypatch):
    """Match 33 T4 Headline (#47 Junta: Venezuela +2 -> Coup Mexico FAILURE:2) regression:
    `_sync_ussr_from_gamelog_lines` must keep Stage 0 `plus_ops` (Venezuela #77) instead of overwriting
    it with Stage 1 `Target: Mexico` (#64), then replay Stage 1 `SELECT_OP_MODE COUP` -> Mexico (#64)
    -> real Game Log die `2` (NOT placeholder die `3`!)."""
    import scripts.play_vs_steam_ai as pvs

    state = {
        "stage": 0,
        "decision_player": "USSR",
        "decision_type": "POINT_NODE",
        "resolving_card_id": 47,
        "event_stage": 0,
        "phase": "HEADLINE",
        "turn": 4,
        "ar": 0,
        "vp": 2,
        "defcon": 3,
        "waiting_for_die": None,
        "us_hand": [],
        "ussr_hand": [],
        "active_effects": [],
    }
    committed = []

    def fake_req(url, payload=None):
        if url.endswith("/summary"):
            return dict(state)
        if url.endswith("/legal_actions"):
            if state["decision_type"] == "POINT_NODE" and state["event_stage"] == 0:
                return {"actions": [
                    {"flat_action_id": 100 + 77, "ui_intent": "country", "target_country_id": 77, "action_name": "PointNode #77 (Venezuela)"},
                    {"flat_action_id": 100 + 64, "ui_intent": "country", "target_country_id": 64, "action_name": "PointNode #64 (Mexico)"},
                ]}
            if state["decision_type"] == "SELECT_OP_MODE":
                return {"actions": [
                    {"flat_action_id": 201, "ui_intent": "op_mode", "semantic_button": "op_mode_coup", "action_name": "OpMode: COUP"},
                    {"flat_action_id": 202, "ui_intent": "op_mode", "semantic_button": "op_mode_realign", "action_name": "OpMode: REALIGN"},
                ]}
            if state["decision_type"] == "POINT_NODE" and state["event_stage"] == 1:
                return {"actions": [
                    {"flat_action_id": 300 + 64, "ui_intent": "country", "target_country_id": 64, "action_name": "PointNode #64 (Mexico)"},
                ]}
            return {"actions": []}
        if url.endswith("/commit_action"):
            aid = int(payload["flat_action_id"])
            committed.append(("action", aid))
            if aid == 177:
                state["decision_type"] = "SELECT_OP_MODE"
                state["event_stage"] = 1
            elif aid == 201:
                state["decision_type"] = "POINT_NODE"
            elif aid == 364:
                state["waiting_for_die"] = {"roll_type": "COUP", "actor": "USSR", "needs_two_dice": False}
            return {"record": {"action_name": f"aid={aid}", "vp": 2, "defcon": 3}}
        if url.endswith("/commit_die_roll"):
            committed.append(("die", int(payload["roller_die"])))
            state["waiting_for_die"] = None
            state["decision_player"] = "US"
            state["defcon"] = 2
            return {"record": {"action_name": f"Roll COUP: {payload['roller_die']}", "vp": 2, "defcon": 2}}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", fake_req)
    gl = [
        "DEFCONimprovesto3",
        "USSRHeadlinesJunta",
        "USHeadlinesMissileEnvy",
        "Event:MissileEnvy",
        "USSRrevealsArmsRace",
        "Event:ArmsRace",
        "Event:Junta",
        "USSR+2inVenezuela[O][2]",
        "Coup (2 Ops):",
        "Target:Mexico",
        "FAILURE:2[+2-2x2=0]",
    ]
    ok = pvs._sync_ussr_from_gamelog_lines("http://mock", gl, dict(state))
    assert ok is True
    assert committed == [("action", 177), ("action", 201), ("action", 364), ("die", 2)]


def test_match35_zero_3op_blockade_do_not_discard_when_shadow_at_ar_select_card():
    """Match 35 T6 AR2 (#10 Blockade with zero >=3-Op cards in US hand) regression:
    When USSR plays #10 Blockade as Event and US holds only <=2-Op cards (plus China Card),
    ts_engine auto-resolves Blockade (wiping West Germany) and advances shadow directly to
    `US SELECT_CARD rcid=0`, while Playdek still displays `Do Not Discard`. The `dnd_hit`
    guard must allow clicking `Do Not Discard` when `resolving_card_id == 0` (NOT only when
    `decision_type != 'SELECT_CARD'`), while still blocking it when `rcid in (10, 95)`!"""
    from pathlib import Path

    us_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    assert 'shadow["decision_type"] != "SELECT_CARD"\n                        or int(shadow.get("resolving_card_id") or 0) == 0' in us_src


def test_match37_quagmire_modal_beats_war_card_and_parses_failed_die():
    """Match 37 T6 AR1 regression:
    1. Discarding a War card (e.g. Brush War / Korean War) while trapped in Quagmire/Bear Trap
       must classify as `trap_result` (NEVER `war_result`, where 'Failed' -> die=1 inverted TRAP_ESCAPE!).
    2. `_parse_trap_escape_outcome` must ignore Quagmire/Bear Trap card rules text ('until successful',
       'to cancel this event') and return 5 (still trapped) on Failed / Remains in play.
    3. Couping / Spacing / Realigning WITH Quagmire/Bear Trap must still classify as coup/space/realign."""
    from alpha_struggle.steam_bridge.playdek_ui import classify_playdek_modal
    from scripts.play_vs_steam_ai import _parse_trap_escape_outcome

    failed_quagmire_war = [
        "BRUSH WAR",
        "QUAGMIRE",
        "On next action round, US player must discard an Operations card",
        "and roll 1-4 to cancel this event. Repeat until successful",
        "Failed",
        "Quagmire remains in play",
    ]
    assert classify_playdek_modal(failed_quagmire_war) == "trap_result"
    assert _parse_trap_escape_outcome(failed_quagmire_war, pip_die=None) == 5

    escaped_quagmire = [
        "DE-STALINIZATION",
        "US discards De-Stalinization*",
        "Trap Roll: 3 <= 4 -- Trap Escaped",
        "Quagmire* is no longer in play.",
    ]
    assert classify_playdek_modal(escaped_quagmire) == "trap_result"
    assert _parse_trap_escape_outcome(escaped_quagmire, pip_die=None) == 2

    # Couping / Realigning / Spacing WITH Quagmire as Ops must NOT be stolen by trap_result
    assert classify_playdek_modal(["QUAGMIRE", "MILITARY COUP", "Result Summary", "Success"]) == "coup_result"
    assert classify_playdek_modal(["BEAR TRAP", "SPACE RACE", "Failure"]) == "space_result"
    assert classify_playdek_modal(["QUAGMIRE", "REALIGNMENT", "Result Summary", "No Change"]) == "realign_result"


def test_match37_us_quagmire_trap_discard_never_triggers_phantom_destalinization(monkeypatch):
    """Match 37 T6 AR2 regression:
    When Playdek shows a US `trap_result` modal for #33 De-Stalinization while shadow lost
    `QUAGMIRE_ACTIVE`, `_sync_us_from_gamelog_lines` must restore `QUAGMIRE_ACTIVE` ([42]) BEFORE
    committing `SelectCard #33`, execute the true `TRAP_ESCAPE` die roll, and NEVER trigger
    `play_mode_event` (which previously caused a phantom De-Stalinization into off-screen Argentina #82!)."""
    from pathlib import Path
    import scripts.play_ussr_vs_steam_ai as pussr
    import scripts.play_vs_steam_ai as pvs

    state = {
        "turn": 6,
        "ar": 2,
        "phase": "ACTION_ROUND",
        "decision_player": "US",
        "decision_type": "SELECT_CARD",
        "resolving_card_id": 0,
        "pending_op_card_id": 0,
        "vp": -11,
        "defcon": 2,
        "waiting_for_die": None,
        "ussr_hand": [],
        "us_hand": [{"id": 33, "name": "De-Stalinization"}],
        "active_effects": [],
    }
    calls = []

    def fake_req(url, payload=None):
        if url.endswith("/summary"):
            return dict(state)
        if url.endswith("/sync_active_effects"):
            calls.append(("sync_active_effects", payload))
            if 42 in (payload.get("active_card_ids") or []):
                state["active_effects"] = ["QUAGMIRE_ACTIVE"]
            return {"added": ["QUAGMIRE_ACTIVE"], "cleared": []}
        if url.endswith("/ensure_card_in_hand"):
            return {"ok": True}
        if url.endswith("/legal_actions"):
            if state["decision_type"] == "SELECT_CARD":
                return {"actions": [
                    {"flat_action_id": 33, "ui_intent": "select_card", "target_card_id": 33, "action_name": "SelectCard #33 (De-Stalinization)"},
                ]}
            if state["decision_type"] == "SELECT_PLAY_MODE":
                return {"actions": [
                    {"flat_action_id": 500, "ui_intent": "play_mode", "semantic_button": "play_mode_event", "action_name": "Resolution: EVENT"},
                ]}
            return {"actions": []}
        if url.endswith("/commit_action"):
            aid = int(payload["flat_action_id"])
            calls.append(("commit_action", aid))
            if aid == 33:
                if "QUAGMIRE_ACTIVE" in state["active_effects"]:
                    state["decision_type"] = "WAIT_DIE"
                    state["waiting_for_die"] = {"roll_type": "TRAP_ESCAPE", "actor": "US", "needs_two_dice": False}
                else:
                    state["decision_type"] = "SELECT_PLAY_MODE"
            return {"record": {"action_name": f"aid={aid}", "vp": -11, "defcon": 2}}
        if url.endswith("/commit_die_roll"):
            calls.append(("commit_die_roll", int(payload["roller_die"])))
            state["waiting_for_die"] = None
            state["active_effects"] = []
            state["decision_player"] = "USSR"
            return {"record": {"action_name": f"Roll TRAP_ESCAPE: {payload['roller_die']}", "vp": -11, "defcon": 2}}
        return {"ok": True}

    monkeypatch.setattr(pussr, "_req", fake_req)
    monkeypatch.setattr(pvs, "_req", fake_req)
    ok = pussr._sync_us_from_gamelog_lines(
        "http://mock",
        ["De-Stalinization*", "Quagmire", "Escaped"],
        dict(state),
        modal_card_id=33,
        modal_mode="trap",
        modal_die=2,
    )
    assert ok is True
    assert calls == [
        ("sync_active_effects", {"active_card_ids": [42], "clear_missing": False}),
        ("commit_action", 33),
        ("commit_die_roll", 2),
    ]

    # Also verify mode_map in USSR driver & trap_result handling in US driver never map trap_result -> "event"
    root = Path(__file__).resolve().parents[1]
    ussr_src = (root / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    us_src = (root / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    assert '"trap_result": "trap"' in ussr_src
    assert '"trap_result": "event"' not in ussr_src
    assert 'elif modal_kind == "trap_result":' in us_src
    assert "Restored BEAR_TRAP_ACTIVE before USSR trap-discard modal" in us_src


def test_match37_missed_influence_pans_bottom_edge_country_before_glow_check():
    """Verify USSR missed-influence recovery pans South before running `_detect_live_pulsing_countries`
    when `retry_cid` sits behind the bottom hand tray (e.g. Argentina #82, Uruguay #83, South Africa #63),
    and still refuses blind clicks when the model's target is genuinely unlit on Steam."""
    from pathlib import Path

    ussr_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "if (float(ry_chk) + c_dy) > 0.75:" in ussr_src
    assert "c_dy, p_d_check = _pan_map_for_country(hud_url, float(ry_chk), c_dy)" in ussr_src
    assert "Refusing blind missed-influence country pick" in ussr_src


def test_match38_windows_window_finder_checks_twilightstruggle_exe():
    """Match 38 T3 AR1 regression: on Windows, `find_twilight_window` must verify the window's
    owning process executable via `QueryFullProcessImageNameW` (`twilightstruggle.exe`) so a
    maximized browser/IDE/Antigravity window titled 'Twilight Struggle ...' never hijacks capture
    from the real 1600x900 `TwilightStruggle.exe` client."""
    from pathlib import Path

    wio_src = (Path(__file__).resolve().parents[1] / "alpha_struggle" / "steam_bridge" / "window_io.py").read_text(encoding="utf-8")
    assert "QueryFullProcessImageNameW" in wio_src
    assert 'if exe_low and exe_low != "twilightstruggle.exe":' in wio_src
    assert "found_exact_exe" in wio_src


def test_match38_ussr_second_headline_not_hijacked_by_action_round_floating_desync():
    """Match 38 T8 Headline (#89 KAL-007 vs USSR 2nd Headline #30 Decolonization) regression:
    1. Match 35's Headline floating-card ACTION_ROUND fallback MUST require `shadow.get('phase') == 'ACTION_ROUND'`
       so it never clobbers `HEADLINE / US / SELECT_OP_MODE` into `ACTION_ROUND / SELECT_PLAY_MODE` when
       USSR's 2nd Headline (`#30 Decolonization` -> 'Place 4 Influence') is simply waiting for US's 1st
       Headline (`#89 KAL-007`) to be drained.
    2. The 2nd-Headline US-drain handler must accept either `resolving_card_id != 0` or `pending_op_card_id != 0`."""
    from pathlib import Path

    ussr_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert 'and shadow.get("phase") == "ACTION_ROUND"\n            and (\n                shadow.get("decision_player") == "US"' in ussr_src
    assert 'int(shadow.get("resolving_card_id") or 0) != 0 or int(shadow.get("pending_op_card_id") or 0) != 0' in ussr_src


def test_match34_35_quagmire_banner_icon_check_runs_after_continue_dismissal():
    """Match 34 T5 AR1 & Match 35 T6 AR4 regression:
    When Playdek already moved to the blue `TURN N ROUND M` Continue banner (occluding the top-left
    active-effect icon tray), `run_vs_steam_ai` must click `Banner Continue` and wait for the banner
    to clear BEFORE running `_sync_active_effect_icons` to determine `TRAP_ESCAPE` outcome (3 vs 6)."""
    from pathlib import Path

    us_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    idx_cont = us_src.index('"Banner Continue"')
    idx_post = us_src.index("if defer_trap_icon_check:")
    assert idx_post > idx_cont, "Quagmire icon fallback must run AFTER Banner Continue clears!"
    assert "US Trap Escape Post-Banner icon check" in us_src


def test_match38_truncated_headline_scoring_and_cross_phase_modal_guard():
    """Match 38 T5 Headline regression:
    1) Right-clipped Scoring titles in Playdek's narrow Headline Game Log popup (e.g.
       'USSRHeadlinesAfricaSco' -> #79 Africa Scoring, 'USSRHeadlinesMiddleEastSc' -> #3)
       must match deterministically while bare map region names ('Africa', 'Europe') remain blocked.
    2) An AR >= 1 modal (e.g. T5 AR1 #105 Special Relationship coup_result) must NEVER be fed into
       shadow's HEADLINE phase if Headline sync failed to advance shadow out of HEADLINE.
    """
    from pathlib import Path
    import scripts.play_vs_steam_ai as pvs

    # Bare map labels must still be rejected as Scoring cards
    assert pvs._safe_match_card("Africa", min_score=0.72) is None
    assert pvs._safe_match_card("Europe", min_score=0.72) is None
    assert pvs._safe_match_card("Middle East", min_score=0.72) is None

    # Right-clipped Scoring titles in Headline Game Log must match
    m_af = pvs._safe_match_card("AfricaSco", min_score=0.72)
    assert m_af is not None and int(m_af[0]) == 79
    m_eu = pvs._safe_match_card("EuropeScor", min_score=0.72)
    assert m_eu is not None and int(m_eu[0]) == 2

    assert (
        pvs._extract_ussr_headline_card(
            ["Continue", "DEFCONimprovest03", "USSRHeadlinesAfricaSco", "USHeadlinesDefectors", "Event:Defectors"],
            excluded_ids={103},
        )
        == 79
    )
    assert (
        pvs._extract_ussr_headline_card(
            ["USSRHeadlinesMiddleEastSc", "USHeadlinesDefectors"],
            excluded_ids={103},
        )
        == 3
    )

    us_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "Refusing to feed AR{hud.get('ar')} modal" in us_src
    assert "bot_hl_items = ocr_roi(perceptor, f_hl_bright" in us_src


def test_salt_discard_confirm_mismatch_guard_and_ussr_trap_modal_die(monkeypatch):
    """T9 AR3 SALT Negotiations + T5 AR1 Bear Trap regressions (2026-12-31 human match):
    1) `_confirm_btn_matches_card` rejects clicking 'RecoverSpecial Relationship' when the model
       wanted #74 (The Voice of America) after an inertial discard-tray scroll drift.
    2) USSR `trap_result` modal with `modal_die=2` commits `roller_die=2` instead of falling back to 6.
    """
    import scripts.play_vs_steam_ai as pvs

    assert pvs._confirm_btn_matches_card("RecoverSpecial Relationship", 74) is False
    assert pvs._confirm_btn_matches_card("Recover The Voice of America", 74) is True
    assert pvs._confirm_btn_matches_card("Copy Special Relationship", 105) is True
    assert pvs._confirm_btn_matches_card("Confirm", 74) is True

    committed_rolls: list[int] = []
    state = {"waiting_for_die": None, "decision_player": "USSR"}

    def _fake_req(url, body=None, method="POST"):
        if url.endswith("/summary"):
            return {
                "phase": "ACTION_ROUND",
                "turn": 5,
                "ar": 1,
                "decision_player": state["decision_player"],
                "decision_type": "SELECT_CARD",
                "resolving_card_id": 0,
                "pending_op_card_id": 0,
                "us_hand": [],
                "active_effects": ["BEAR_TRAP_ACTIVE"],
                "defcon": 2,
                "vp": 9,
                "waiting_for_die": state["waiting_for_die"],
                "is_terminal": False,
            }
        if url.endswith("/ensure_card_in_hand"):
            return {"ok": True}
        if url.endswith("/legal_actions"):
            return {"actions": [{"flat_action_id": 44, "target_card_id": 44, "action_name": "SelectCard #44"}]}
        if url.endswith("/commit_action"):
            state["waiting_for_die"] = {"roll_type": "TRAP_ESCAPE", "actor": "USSR"}
            return {"record": {"action_name": "SelectCard #44", "vp": 9, "defcon": 2}}
        if url.endswith("/commit_die_roll"):
            committed_rolls.append(int(body["roller_die"]))
            state["waiting_for_die"] = None
            state["decision_player"] = "US"
            return {"record": {"action_name": f"Roll TRAP_ESCAPE: {body['roller_die']}", "vp": 9, "defcon": 2}}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req)
    ok = pvs._sync_ussr_from_gamelog_lines(
        "http://fake",
        ["Bear Trap", "USSR discards a card"],
        _fake_req("/summary"),
        modal_card_id=44,
        modal_mode="trap",
        modal_die=2,
    )
    assert ok is True
    assert committed_rolls == [2]


def test_import_live_steam_state_scan_edges_updates_offscreen_argentina(monkeypatch):
    """T10 AR3 Marshall Plan missed-Game-Log regression (2026-12-31 human match):
    When `import_live_steam_state(..., full_scan=False, scan_edges=True)` runs after a missed
    opponent Game Log, it must pan North/South via `_scan_edge_map_countries` so off-screen
    edge countries (Argentina #82, Uruguay #83, Nordics) are refreshed from live Steam (e.g.
    updating stale shadow Argentina 0/2 -> live 0/3) instead of keeping stale shadow values.
    """
    from pathlib import Path
    import scripts.import_steam_state as iss

    frame = np.full((1280, 2048, 3), 120, dtype=np.uint8)
    imported_payloads: list[dict] = []
    edge_scan_called = {"n": 0}

    def _fake_req(url, body=None, method="POST"):
        if url.endswith("/api/state"):
            return {}
        if url.endswith("/summary"):
            return {
                "turn": 10,
                "ar": 3,
                "phase": "ACTION_ROUND",
                "countries": {"82": [0, 2], "83": [2, 0], "1": [6, 0]},
            }
        if url.endswith("/import_board_state"):
            imported_payloads.append(dict(body or {}))
            return {"ok": True, "legal_count": 7}
        return {"ok": True}

    class _FakePerceptor:
        def detect_hand_cards(self, _f, _roi):
            return []

        def ocr_roi(self, _f, _roi):
            return []

    monkeypatch.setattr(iss, "_req", _fake_req)
    monkeypatch.setattr(iss, "_capture_raw", lambda _u: frame)
    monkeypatch.setattr(iss, "ScreenPerceptor", _FakePerceptor)
    monkeypatch.setattr(iss, "ocr_roi", lambda *_a, **_kw: [])
    monkeypatch.setattr(iss, "has_modal_confirm_circle", lambda _f: False)
    monkeypatch.setattr(iss, "has_center_card_preview", lambda _f: False)
    monkeypatch.setattr(iss, "is_player_hand_tab_active", lambda _f: True)
    monkeypatch.setattr(iss, "detect_camera_dy", lambda _f: 0.0)
    monkeypatch.setattr(iss, "read_top_hud", lambda _p, _f: {"turn": 10, "ar": 3, "is_headline": False, "active_side": "US", "vp": 5, "defcon": 2})
    monkeypatch.setattr(iss, "read_china_card_and_hand_counts", lambda _p, _f: {"china_card_holder": "US", "china_card_playable": True})
    monkeypatch.setattr(iss, "read_space_and_milops", lambda _f: {"us_space": 7, "ussr_space": 6, "us_mil_ops": 2, "ussr_mil_ops": 3})
    monkeypatch.setattr(iss, "read_board_countries_from_frame", lambda *a, **kw: {1: (6, 0)})

    def _fake_edge_scan(_hud, _p, _xy, board):
        edge_scan_called["n"] += 1
        out = dict(board)
        out[82] = (0, 3)  # Live Steam Argentina is 0/3, NOT stale shadow 0/2!
        return out

    monkeypatch.setattr(iss, "_scan_edge_map_countries", _fake_edge_scan)
    iss.import_live_steam_state("http://hud", "http://eng", full_scan=False, scan_edges=True)
    assert edge_scan_called["n"] == 1
    assert imported_payloads and imported_payloads[-1]["countries"]["82"] == [0, 3]

    root = Path(__file__).resolve().parents[1]
    assert "import_live_steam_state(hud_url, engine_url, scan_edges=True, scan_piles=True)" in (root / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "scan_edges=True," in (root / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "scan_piles=True," in (root / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")


def test_find_open_gamelog_popup_spans_survives_retina_dense_bottom_text_columns():
    """T10 AR3 Marshall Plan Game Log regression (2026-12-31 human match):
    On crisp 2048x1280 Retina frames, a tall Game Log popup packed with 3 stacked text lines in
    y=0.945..0.990 can have individual 1px vertical letter-stem columns with raw `m_bot < 0.30`
    even while smoothed `sm_bot >= 0.55`. `find_open_gamelog_popup_spans` must NOT fracture the
    popup in half and return []!
    """
    from alpha_struggle.steam_bridge.playdek_ui import find_open_gamelog_popup_spans

    frame = np.full((1280, 2048, 3), (140, 130, 120), dtype=np.uint8)
    # Paint dark-navy US hand tray outside popup (B - R = +45, must be rejected)
    frame[int(0.76 * 1280) : int(0.995 * 1280), int(0.05 * 2048) : int(0.95 * 2048)] = (75, 45, 30)
    # Paint realistic warm-charcoal Marshall Plan Game Log popup at x=[0.53..0.725]
    px0, px1 = int(0.53 * 2048), int(0.725 * 2048)
    frame[int(0.74 * 1280) : int(0.995 * 1280), px0:px1] = (32, 38, 45)
    # Paint dense stacked bright-beige vertical text stems right down the middle of y=0.945..0.990
    # so raw m_bot drops to ~0.18 on those 2px stems while smoothed sm_bot stays > 0.60!
    mid_x = (px0 + px1) // 2
    frame[int(0.945 * 1280) : int(0.985 * 1280), mid_x : mid_x + 2] = (150, 210, 235)
    spans = find_open_gamelog_popup_spans(frame)
    assert len(spans) == 1
    assert 0.52 <= spans[0][0] <= 0.54 and 0.715 <= spans[0][1] <= 0.735


def test_missile_envy_for_operations_rejects_neutral_cards_and_retries_floating_dock():
    """T4 Headline Missile Envy regression (2027-01-01 vs Kongie):
    When Playdek prompts 'Select Use For Operations' for Missile Envy (#49), ONLY strictly
    USSR-aligned cards (e.g. #56 Muslim Revolution) can produce that prompt — both US AND
    Neutral cards (e.g. #24 Indo-Pakistani War) fire their Event immediately! The alignment
    guard must require `side == 'USSR'` (not merely `side != 'US'`) and retry reading the
    floating dock once if the card is still finishing its slide-down animation.
    """
    from pathlib import Path

    us_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    assert 'not (_for_ops_only and _fc_side != "USSR")' in us_src
    assert 'not (_for_ops_only and _h_side != "USSR")' in us_src
    assert 'not (_for_ops_only and _gs_side != "USSR")' in us_src
    assert "if fc_pre_me is None and _for_ops_only:" in us_src


def test_t7_headline_salt_empty_discard_reshuffle_and_continue_banner_guards():
    """T7 Headline SALT Negotiations regression (2027-01-01 vs Kongie):
    1) `ShadowEngineBridge.sync_observed_hand` at new-turn HEADLINE must detect a deck *RESHUFFLE*
       whenever any newly dealt hand card was sitting in shadow's DISCARD_PILE, moving ALL remaining
       DISCARD_PILE cards back into DRAW_DECK so the model knows the discard pile is empty before
       deciding whether to headline SALT (#43) / Star Wars (#85).
    2) `import_board_state` with `preserve_existing=True` and `forced_card_id > 0` must use
       `HAND_USSR_UNKNOWN`/`HAND_US_UNKNOWN` (not nonexistent `CardLocation.USSR_HAND`).
    3) `play_vs_steam_ai.py` discard-pile handler must dismiss blocking 'Continue' banners (e.g.
       SALT 'DEFCON CHANGE: 5'), align shadow to USSR's Headline card, and click 'Pass' when the
       DISCARD pile is genuinely empty.
    """
    from pathlib import Path
    from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge, _get_ts

    ts = _get_ts()
    br = ShadowEngineBridge.__new__(ShadowEngineBridge)
    br.state = ts.GameState()
    ts.Engine.init_game(br.state, 2026)
    br.synced_turns = {"US": 0, "USSR": 0}
    br.history = []
    br._autosave = lambda: None
    br.model_update = 0
    br.model_label = "test"
    br.backend_kind = "test"
    br.device = "cpu"
    br.use_mcts = False
    br.macro_influence = False

    # Set up T7 HEADLINE with 5 cards in shadow DISCARD_PILE (including #43 SALT and #74 VOA)
    br.state.turn = 7
    br.state.action_round = 0
    br.state.current_phase = ts.Phase.HEADLINE
    for cid_d in (43, 74, 23, 36, 47):
        br.state.set_card_location(cid_d, ts.CardLocation.DISCARD_PILE)

    # Steam deals #43 SALT Negotiations (previously in DISCARD_PILE!) into US's T7 hand -> proves *RESHUFFLE*!
    res = br.sync_observed_hand("US", [43, 62, 73, 70, 79, 108, 63, 53, 74])
    assert res["reshuffled_discard_cleared"] >= 5
    for cid_d in (23, 36, 47):
        assert br.state.get_card_location(cid_d) == ts.CardLocation.DRAW_DECK

    # Also verify forced_card_id preservation AND discard/removed pile accuracy in import_board_state:
    # (a) Explicit empty `discard_pile=[]` must NOT re-copy stale DISCARD_PILE cards from `prev_st`!
    br.state.set_card_location(23, ts.CardLocation.DISCARD_PILE)
    br.state.set_card_location(36, ts.CardLocation.REMOVED_FROM_GAME)
    br.state.forced_card_id = 49
    br.state.forced_card_player = ts.Player.USSR
    br.state.set_card_location(49, ts.CardLocation.HAND_USSR_UNKNOWN)
    base_countries = {"1": [4, 0], "7": [0, 4], "8": [4, 0], "10": [0, 4], "14": [0, 6], "15": [0, 7], "25": [2, 4], "40": [2, 0]}
    imp_empty = br.import_board_state(
        {
            "turn": 7,
            "ar": 1,
            "phase": "ACTION_ROUND",
            "decision_player": "USSR",
            "vp": -8,
            "defcon": 5,
            "countries": base_countries,
            "us_hand": [62, 73, 70, 79, 108, 63, 53, 74],
            "discard_pile": [],
            "preserve_existing": True,
        }
    )
    assert imp_empty["ok"] is True
    assert br.state.get_card_location(23) == ts.CardLocation.DRAW_DECK  # honored explicit []!
    assert br.state.get_card_location(36) == ts.CardLocation.REMOVED_FROM_GAME  # preserved REMOVED!

    # (b) 1-turn rollback (`prev_st.turn == turn + 1`) with `discard_pile=None` preserves both DISCARD and REMOVED!
    br.state.set_card_location(23, ts.CardLocation.DISCARD_PILE)
    br.state.set_card_location(47, ts.CardLocation.DISCARD_PILE)
    imp_rb = br.import_board_state(
        {
            "turn": 6,
            "ar": 7,
            "phase": "ACTION_ROUND",
            "decision_player": "US",
            "vp": -8,
            "defcon": 2,
            "countries": base_countries,
            "us_hand": [62, 73, 70],
            "preserve_existing": True,
        }
    )
    assert imp_rb["ok"] is True
    assert br.state.get_card_location(23) == ts.CardLocation.DISCARD_PILE
    assert br.state.get_card_location(47) == ts.CardLocation.DISCARD_PILE
    assert br.state.get_card_location(36) == ts.CardLocation.REMOVED_FROM_GAME

    # (c) Re-import where a previously discarded card (#23) re-appears in `us_hand` detects *RESHUFFLE*
    #     and clears remaining stale DISCARD_PILE (#47 -> DRAW_DECK) while keeping REMOVED (#36)!
    imp_shuf = br.import_board_state(
        {
            "turn": 7,
            "ar": 0,
            "phase": "HEADLINE",
            "decision_player": "US",
            "vp": -8,
            "defcon": 3,
            "countries": base_countries,
            "us_hand": [23, 62, 73, 70, 79, 108, 63, 53, 74],
            "preserve_existing": True,
        }
    )
    assert imp_shuf["ok"] is True
    assert br.state.get_card_location(47) == ts.CardLocation.DRAW_DECK
    assert br.state.get_card_location(36) == ts.CardLocation.REMOVED_FROM_GAME

    us_src = (Path(__file__).resolve().parents[1] / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "Discard-pile event blocked by 'Continue' banner" in us_src
    assert "Empty DiscardPile Pass" not in us_src  # zero blind Pass fallback!
    assert "if not is_shadow_discard_pick and shadow.get(\"decision_player\") == \"USSR\":" in us_src


def test_extract_gamelog_exact_vp_handles_wrapped_and_even_lines():
    """Exact Jan 1 live match regression (L916/L1118/L1392): Game Log `Score is ...` lines
    must parse wrapped US/USSR scores, `Score is even.`, and ignore terminal >=20 scores."""
    from scripts import play_vs_steam_ai as pvs

    assert pvs._extract_gamelog_exact_vp(["USgains3VP.ScoreisUS4."]) == 4
    assert pvs._extract_gamelog_exact_vp(["Event:CampDavidAccords*", "USgains1VP.Scoreiseven."]) == 0
    assert pvs._extract_gamelog_exact_vp(["Turn6,USSRAR2", "ArmsRace", "Event:ArmsRace", "USSRgains3VP.Score isUS", "2."]) == 2
    assert pvs._extract_gamelog_exact_vp(["USSRgains5VP.ScoreisUSSR", "12."]) == -12
    assert pvs._extract_gamelog_exact_vp(["USgains 1 VP.Score isUS 1."]) == 1
    # Multiple VP lines in one Headline -> take the LAST final score
    assert pvs._extract_gamelog_exact_vp(["USgains2VP.ScoreisUS4.", "USSRgains5VP.ScoreisUSSR1."]) == -1
    # Terminal score >= 20 must NOT be synced via scalar sync
    assert pvs._extract_gamelog_exact_vp(["USgains5VP.ScoreisUS20."]) is None
    assert pvs._extract_gamelog_exact_vp(["PlaceInfluence(3Ops):", "USSR+3inChile[0][3]"]) is None


def test_sync_live_hud_scalars_preserves_persistent_vp_drift_across_ars(monkeypatch):
    """Exact Jan 1 live match regression (T6 AR1..T7 AR4): a genuine persistent -7 VP drift
    must NOT be starved across 10 ARs when each US AR transitions through resolving_card_id != 0
    and USSR opponent turns, even as real gameplay shifts both shadow & live VP in lockstep!"""
    from scripts import play_vs_steam_ai as pvs

    pvs._PENDING_VP_JUMP = None
    pvs._PENDING_VP_DELTA = None
    pvs._PENDING_VP_JUMP_COUNT = 0
    pvs._PENDING_DEFCON_JUMP = None
    synced: list[dict] = []

    def _fake_req(url: str, body=None, method="POST"):
        if url.endswith("/sync_scalars"):
            synced.append(dict(body))
            return {"changed": body}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req)
    # Simulate 4 consecutive ARs with persistent -7 VP drift (12 vs 5, 9 vs 2, 6 vs -1, 6 vs -1),
    # interleaved with resolving_card_id != 0 and USSR opponent turns every AR!
    ar_pairs = [(12, 5), (9, 2), (6, -1), (6, -1)]
    for idx, (sh_vp, live_vp) in enumerate(ar_pairs, 1):
        sh_us = {
            "decision_player": "US",
            "waiting_for_die": None,
            "resolving_card_id": 0,
            "vp": sh_vp,
            "defcon": 2,
            "turn": 6,
            "phase": "ACTION_ROUND",
        }
        pvs._sync_live_hud_scalars(
            "http://eng",
            {"vp": live_vp, "defcon": 2, "turn": 6, "ar": idx, "active_side": "US", "is_headline": False},
            sh_us,
        )
        if idx < 4:
            assert synced == [], f"Should still wait for 4th frame at AR{idx}, got {synced}"
            # Interleaved mid-card resolution + USSR turn must NOT wipe the pending VP drift counter!
            sh_mid = dict(sh_us, resolving_card_id=107)
            pvs._sync_live_hud_scalars(
                "http://eng",
                {"vp": live_vp, "defcon": 2, "turn": 6, "ar": idx, "active_side": "US", "is_headline": False},
                sh_mid,
            )
            sh_opp = dict(sh_us, decision_player="USSR")
            pvs._sync_live_hud_scalars(
                "http://eng",
                {"vp": live_vp, "defcon": 2, "turn": 6, "ar": idx, "active_side": "USSR", "is_headline": False},
                sh_opp,
            )
    assert synced == [{"vp": -1}], f"Expected persistent -7 VP drift to sync on AR4, got {synced}"


def test_space_box4_headline_scoring_thumbnail_and_gamelog_vp_sync(monkeypatch):
    """Exact Jan 1 T6 Headline regression (L870-L885 & L916):
    1. Top-right Headline thumbnail reading bare 'EUROPE' (gold 'SCORING' clipped/faint) must match #2 Europe Scoring
       instead of committing dummy #30 Decolonization.
    2. `_sync_ussr_from_gamelog_lines` must immediately sync shadow VP to explicit Game Log `Score is ...`.
    3. Both US & USSR drivers wire Game Log exact VP sync and Space Box 4 preview handoff."""
    from pathlib import Path
    from scripts import play_vs_steam_ai as pvs

    committed: list[int] = []
    ensured: list[int] = []

    def _fake_req_align(url: str, body=None, timeout=10.0):
        if url.endswith("/ensure_card_in_hand"):
            ensured.append(int(body["card_id"]))
            return {"ok": True}
        if url.endswith("/legal_actions"):
            return {
                "actions": [
                    {"flat_action_id": 10, "target_card_id": 2, "action_name": "SelectCard #2 (Europe Scoring)"},
                    {"flat_action_id": 20, "target_card_id": 30, "action_name": "SelectCard #30 (Decolonization)"},
                ]
            }
        if url.endswith("/commit_action"):
            committed.append(int(body["flat_action_id"]))
            return {"record": {"action_name": "SelectCard #2 (Europe Scoring)", "vp": 5, "defcon": 3}}
        if url.endswith("/summary"):
            return {
                "phase": "HEADLINE",
                "turn": 6,
                "ar": 0,
                "decision_player": "US",
                "decision_type": "SELECT_CARD",
                "resolving_card_id": 0,
                "vp": 5,
                "defcon": 3,
                "is_terminal": False,
                "us_hand": [{"id": 30}, {"id": 70}],
                "history": [],
            }
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req_align)
    monkeypatch.setattr(pvs, "ocr_roi", lambda perc, frame, roi: [("EUROPE", 0.92, [0.85, 0.08])] if roi == [0.75, 0.03, 0.94, 0.22] else [])
    monkeypatch.setattr(pvs, "read_floating_event_card", lambda perc, frame: None)
    monkeypatch.setattr(pvs, "_capture_raw", lambda hud_url: None)

    shadow_hl = {
        "phase": "HEADLINE",
        "turn": 6,
        "ar": 0,
        "decision_player": "USSR",
        "decision_type": "SELECT_CARD",
        "resolving_card_id": 0,
        "vp": 12,
        "defcon": 3,
        "us_hand": [{"id": 30}, {"id": 70}],
        "history": [],
    }
    ok = pvs._align_shadow_to_us_event(
        "http://hud", "http://eng", None, np.zeros((640, 1024, 3), dtype=np.uint8), {}, {"ar": 0}, shadow_hl
    )
    assert ok is True
    assert ensured == [2], f"Must identify #2 Europe Scoring from top-right 'EUROPE', got {ensured}"
    assert committed == [10], f"Must commit #2 Europe Scoring (flat_action_id=10), got {committed}"

    # Verify structural wiring in both US and USSR drivers
    root = Path(__file__).resolve().parents[1]
    us_src = (root / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    ussr_src = (root / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "ev_cid_hint=sb4_hint" in us_src
    assert "Cached Headline preview card #" in us_src
    assert "Missed USSR Headline Scoring modal card=#" in us_src
    assert "Game Log exact VP sync ->" in us_src
    assert "Game Log exact VP sync ->" in ussr_src


def test_headline_align_prefers_live_screen_over_stale_preview_hint_and_rejects_map_labels(monkeypatch):
    """Exact Jan 1 T5 Grain Sales stall regression (logs/steam_ai_20270101_153210.log):
    1. A stale/misread cached preview hint (`ev_cid_hint=29` East European Unrest) MUST NOT override
       the live revealed USSR Headline card (`#33 De-Stalinization*`) read from top-right thumbnail / dock.
    2. `_read_grain_sales_stolen_card` MUST reject bare world-map country labels ('France' -> #17,
       'Pakistan' -> #24) and scan the tight center preview box [0.34..0.68, 0.12..0.62] first."""
    from scripts import play_vs_steam_ai as pvs

    committed: list[int] = []
    ensured: list[int] = []

    def _fake_req(url: str, body=None, timeout=10.0):
        if url.endswith("/ensure_card_in_hand"):
            ensured.append(int(body["card_id"]))
            return {"ok": True}
        if url.endswith("/legal_actions"):
            return {
                "actions": [
                    {"flat_action_id": 28, "target_card_id": 29, "action_name": "SelectCard #29 (East European Unrest)"},
                    {"flat_action_id": 32, "target_card_id": 33, "action_name": "SelectCard #33 (De-Stalinization)"},
                ]
            }
        if url.endswith("/commit_action"):
            committed.append(int(body["flat_action_id"]))
            return {"record": {"action_name": "SelectCard #33 (De-Stalinization)", "vp": 2, "defcon": 3}}
        if url.endswith("/summary"):
            return {
                "phase": "HEADLINE",
                "turn": 5,
                "ar": 0,
                "decision_player": "US",
                "decision_type": "SELECT_CARD",
                "resolving_card_id": 0,
                "vp": 2,
                "defcon": 3,
                "is_terminal": False,
                "us_hand": [{"id": 67}],
                "history": [],
            }
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req)
    monkeypatch.setattr(
        pvs,
        "ocr_roi",
        lambda perc, frame, roi: [("DE-STALINIZATION*", 0.95, [0.85, 0.09])] if roi == [0.75, 0.03, 0.94, 0.22] else [],
    )
    monkeypatch.setattr(pvs, "read_floating_event_card", lambda perc, frame: None)
    monkeypatch.setattr(pvs, "_capture_raw", lambda hud_url: None)

    shadow_hl = {
        "phase": "HEADLINE",
        "turn": 5,
        "ar": 0,
        "decision_player": "USSR",
        "decision_type": "SELECT_CARD",
        "resolving_card_id": 0,
        "vp": 2,
        "defcon": 3,
        "us_hand": [{"id": 67}],
        "history": [],
    }
    ok = pvs._align_shadow_to_us_event(
        "http://hud",
        "http://eng",
        None,
        np.zeros((640, 1024, 3), dtype=np.uint8),
        {},
        {"ar": 0},
        shadow_hl,
        ev_cid_hint=29,  # stale/misread preview hint!
    )
    assert ok is True
    assert ensured == [33], f"Live top-right #33 must override stale hint #29, got {ensured}"
    assert committed == [32]

    # 2. Bare map labels ('France', 'Pakistan') must be rejected by _read_grain_sales_stolen_card
    monkeypatch.setattr(pvs, "has_center_card_preview", lambda frame: True)
    monkeypatch.setattr(
        pvs,
        "ocr_roi",
        lambda perc, frame, roi: [("France", 0.95, [0.38, 0.23]), ("Pakistan", 0.95, [0.66, 0.38])],
    )
    assert pvs._read_grain_sales_stolen_card(None, np.zeros((640, 1024, 3), dtype=np.uint8)) is None


def test_vp_sign_flip_requires_4_frames_and_five_year_plan_phantom_discard_and_ussr_parity(monkeypatch):
    """Exact Jan 1 match 153210 audit regressions (L91 & L1277) + USSR parity:
    1. Small sign-flipping VP animation (+2 -> -2, delta=4) MUST require 4 frames (not 3!).
    2. US Five Year Plan (#5) phantom shadow rcid=85 MUST NOT open DISCARD tab without live Steam prompt.
    3. USSR driver removes blind Empty Event Pass / highest-Ops fallback on SALT (#43) / Aldrich Ames (#98),
       opens DISCARD tab for SALT (#43), and supports Space Box 4 revealed US Headline."""
    from pathlib import Path
    from scripts import play_vs_steam_ai as pvs

    # 1. Small sign flip (+2 -> -2) must be rejected for 3 frames and only sync on the 4th!
    pvs._PENDING_VP_JUMP = None
    pvs._PENDING_VP_DELTA = None
    pvs._PENDING_VP_JUMP_COUNT = 0
    pvs._PENDING_DEFCON_JUMP = None
    synced: list[dict] = []

    def _fake_req(url: str, body=None, method="POST"):
        if url.endswith("/sync_scalars"):
            synced.append(dict(body))
            return {"changed": body}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req)
    sh = {
        "decision_player": "US",
        "waiting_for_die": None,
        "resolving_card_id": 0,
        "vp": 2,
        "defcon": 5,
        "turn": 1,
        "phase": "ACTION_ROUND",
    }
    hud_flip = {"vp": -2, "defcon": 5, "turn": 1, "ar": 2, "active_side": "US", "is_headline": False}
    for _ in range(3):
        pvs._sync_live_hud_scalars("http://eng", hud_flip, sh)
    assert synced == [], f"3-frame sign flip (+2 -> -2) must be rejected, got {synced}"
    pvs._sync_live_hud_scalars("http://eng", hud_flip, sh)
    assert synced == [{"vp": -2}]

    # 2 & 3. Structural guards in US and USSR drivers
    root = Path(__file__).resolve().parents[1]
    us_src = (root / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    ussr_src = (root / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "_recent_five_year_plan =" in us_src
    assert "and not _recent_five_year_plan" in us_src
    assert "Empty Event Pass" not in ussr_src  # zero blind Pass fallback on USSR side too!
    assert "Refusing blind heuristic/Pass fallback for event picker" in ussr_src
    assert "Space Box 4: using revealed US Headline #" in ussr_src
    assert "Discard-pile event (rcid=#{rcid}) -> opening DISCARD tab" in ussr_src


def test_cia_created_dual_ops_gamelog_picks_ussr_influence_not_us_coup(monkeypatch):
    """Exact Jan 1 match 164042 T3 AR1 regression:
    `_sync_ussr_from_gamelog_lines` on #26 CIA Created* (Event First) parses USSR's own
    `Place Influence (1 Ops)` instead of US's `Coup (1 Ops)`!"""
    from scripts import play_vs_steam_ai as pvs

    committed_modes: list[str] = []
    cia_lines = [
        "Turn3,USSRAR1",
        "CIA Created*",
        "Event:ClACreated*",
        "Coup (1 Ops):",
        "Target:Egypt",
        "SUCCESS:4[+1-2x2=1]",
        "USSR-1inEgypt[0][1]",
        "USMilitaryOpsto1",
        "DEFCONdegradesto2",
        "PlaceInfluence(1 Ops):",
        "USSR+1inSaharanStates",
        "[0][1]",
    ]
    sh_cia = {
        "turn": 3,
        "ar": 1,
        "phase": "ACTION_ROUND",
        "decision_player": "USSR",
        "decision_type": "SELECT_OP_MODE",
        "resolving_card_id": 0,
        "pending_op_card_id": 26,
        "vp": -8,
        "defcon": 2,
        "us_hand": [],
        "ussr_hand": [],
        "active_effects": [],
        "waiting_for_die": None,
        "is_terminal": False,
    }
    state_ref = [dict(sh_cia)]

    def _fake_req_cia(url: str, body=None, timeout=10.0):
        if url.endswith("/summary"):
            return dict(state_ref[0])
        if url.endswith("/legal_actions"):
            if state_ref[0]["decision_type"] == "SELECT_OP_MODE":
                return {
                    "actions": [
                        {"flat_action_id": 112, "semantic_button": "op_mode_influence", "action_name": "OpMode: INFLUENCE"},
                        {"flat_action_id": 113, "semantic_button": "op_mode_coup", "action_name": "OpMode: COUP"},
                    ]
                }
            return {
                "actions": [
                    {"flat_action_id": 166, "target_country_id": 50, "action_name": "PointNode #50 (Saharan States)"},
                ]
            }
        if url.endswith("/commit_action"):
            fid = int(body["flat_action_id"])
            if fid == 112:
                committed_modes.append("influence")
                state_ref[0]["decision_type"] = "POINT_NODE"
            elif fid == 113:
                committed_modes.append("coup")
                state_ref[0]["decision_type"] = "POINT_NODE"
            elif fid == 166:
                state_ref[0]["decision_player"] = "US"
                state_ref[0]["decision_type"] = "SELECT_CARD"
            return {"record": {"action_name": f"act#{fid}", "vp": -8, "defcon": 2}}
        return {"ok": True}

    monkeypatch.setattr(pvs, "_req", _fake_req_cia)
    ok_cia = pvs._sync_ussr_from_gamelog_lines("http://eng", cia_lines, dict(sh_cia))
    assert ok_cia is True
    assert committed_modes == ["influence"], f"CIA Created* USSR OpMode must be influence (not US's coup!), got {committed_modes}"


def test_reshuffle_sync_demotes_phantom_known_hands_and_clears_discard_for_us_and_ussr():
    """Exact reshuffle audit regressions (US & USSR):
    1. `_demote_phantom_reshuffle_reveals` demotes phantom `HAND_USSR_KNOWN` / `HAND_US_KNOWN` created
       by `ts_engine`'s `reveal_both_hands()` during TURN_CLEANUP back to `UNKNOWN`, while preserving
       cards that were genuinely KNOWN before TURN_CLEANUP (e.g. CIA Created* / Lone Gunman).
    2. `ensure_card_in_hand` detects deck *RESHUFFLE* when an opponent plays a card from shadow's
       `DISCARD_PILE` (outside SALT #43 / Star Wars #85) and clears ALL remaining `DISCARD_PILE` cards.
    3. `sync_reshuffle()` clears `DISCARD_PILE` -> `DRAW_DECK` cleanly, wired to `/sync_reshuffle`
       and triggered by explicit `*RESHUFFLE*` Headline Game Logs in both US and USSR drivers."""
    from pathlib import Path
    from alpha_struggle.steam_bridge.shadow_sync import _get_ts, ShadowEngineBridge

    ts = _get_ts()
    br = object.__new__(ShadowEngineBridge)
    br.state = ts.GameState()
    ts.Engine.init_game(br.state, 42)
    br.autosave_path = None
    st = br.state
    st.turn = 7
    st.current_phase = ts.Phase.HEADLINE
    st.action_round = 0

    # 1. Phantom reveal_both_hands() demotion preserves pre-existing known cards (#28) and demotes new phantoms (#5, #103, #23)
    st.set_card_location(28, ts.CardLocation.HAND_USSR_KNOWN)   # genuinely known before T7 cleanup
    st.set_card_location(5, ts.CardLocation.HAND_USSR_KNOWN)    # phantom from reveal_both_hands()
    st.set_card_location(103, ts.CardLocation.HAND_USSR_KNOWN)  # phantom from reveal_both_hands()
    st.set_card_location(23, ts.CardLocation.HAND_US_KNOWN)     # phantom US known from reveal_both_hands()
    demoted = br._demote_phantom_reshuffle_reveals(pre_known_us=set(), pre_known_ussr={28})
    assert sorted(demoted) == [5, 23, 103], f"Expected phantom [5, 23, 103] demoted, got {demoted}"
    assert st.get_card_location(28) == ts.CardLocation.HAND_USSR_KNOWN
    assert st.get_card_location(5) == ts.CardLocation.HAND_USSR_UNKNOWN
    assert st.get_card_location(103) == ts.CardLocation.HAND_USSR_UNKNOWN
    assert st.get_card_location(23) == ts.CardLocation.HAND_US_UNKNOWN

    # 2. ensure_card_in_hand detects *RESHUFFLE* when opponent plays #50 from shadow DISCARD_PILE
    st.set_card_location(50, ts.CardLocation.DISCARD_PILE)
    st.set_card_location(4, ts.CardLocation.DISCARD_PILE)
    st.set_card_location(79, ts.CardLocation.DISCARD_PILE)
    res_ens = br.ensure_card_in_hand("USSR", 50)
    assert res_ens.get("ok") is True
    assert st.get_card_location(50) == ts.CardLocation.HAND_USSR_UNKNOWN
    assert st.get_card_location(4) == ts.CardLocation.DRAW_DECK
    assert st.get_card_location(79) == ts.CardLocation.DRAW_DECK

    # 3. sync_reshuffle() explicitly clears remaining DISCARD_PILE -> DRAW_DECK
    st.set_card_location(4, ts.CardLocation.DISCARD_PILE)
    st.set_card_location(30, ts.CardLocation.DISCARD_PILE)
    res_shuf = br.sync_reshuffle()
    assert res_shuf["ok"] is True
    assert sorted(res_shuf["cleared"]) == [4, 30]
    assert st.get_card_location(4) == ts.CardLocation.DRAW_DECK
    assert st.get_card_location(30) == ts.CardLocation.DRAW_DECK

    # 3b. sync_observed_hand(..., mark_known=True, preserve_min_size=True) must keep un-observed
    #     placeholder cards as UNKNOWN rather than falsely marking them HAND_USSR_KNOWN!
    br.synced_turns = {"US": 0, "USSR": 0}
    for c in range(1, 111):
        if c != 6 and st.get_card_location(c) in (ts.CardLocation.HAND_USSR_UNKNOWN, ts.CardLocation.HAND_USSR_KNOWN):
            st.set_card_location(c, ts.CardLocation.DRAW_DECK)
    for c in [11, 12, 13, 14, 15, 16]:
        st.set_card_location(c, ts.CardLocation.HAND_USSR_UNKNOWN)
    br.sync_observed_hand("USSR", [11, 12, 13, 14, 15], mark_known=True, preserve_min_size=True)
    for c in [11, 12, 13, 14, 15]:
        assert st.get_card_location(c) == ts.CardLocation.HAND_USSR_KNOWN
    assert st.get_card_location(16) == ts.CardLocation.HAND_USSR_UNKNOWN

    # 4. Structural wiring in server + both US & USSR drivers
    root = Path(__file__).resolve().parents[1]
    srv_src = (root / "scripts" / "shadow_engine_server.py").read_text(encoding="utf-8")
    us_src = (root / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    ussr_src = (root / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert 'parsed.path == "/sync_reshuffle"' in srv_src
    assert "/sync_reshuffle" in us_src
    assert "/sync_reshuffle" in ussr_src


def test_phasing_player_summary_and_opponent_ar_defcon1_checkmate_parity():
    """Match 172308 T9 AR7 regression (US & USSR parity):
    1) ShadowEngineBridge.summary() must expose `phasing_player` so US/USSR distinguish own-AR suicide
       from opponent-AR DEFCON-1 checkmate wins (e.g. Grain Sales -> Star Wars coup on USSR's AR, or
       Lone Gunman / Missile Envy / Che coup on US's AR).
    2) Both US & USSR Pre-Coup-Target DEFCON-1 guards must skip blocking on opponent's phasing turn.
    3) Both US & USSR zero-card Trap PASS must click follow-up 'Commit Your Decision' on Quagmire / Bear Trap.
    4) Both US & USSR Space Box 4 ROIs must cover both 16:10 Mac and 16:9 Windows."""
    br = _make_test_bridge()
    br.import_board_state(
        {
            "turn": 9,
            "ar": 7,
            "phase": "ACTION_ROUND",
            "active_side": "USSR",
            "decision_player": "USSR",
            "vp": 10,
            "defcon": 2,
            "us_hand": [13, 32, 47, 93],
            "ussr_hand": [67, 85],
            "countries": {"70": [3, 5], "71": [7, 4]},
            "preserve_existing": False,
        }
    )
    assert br.summary()["phasing_player"] == "USSR"
    br.commit_action(66)  # #67 Grain Sales to Soviets
    ev_act = next(a for a in br.legal_actions() if "event" in str(a.get("semantic_button", "")))
    br.commit_action(ev_act["flat_action_id"])
    sh = br.summary()
    assert sh["phasing_player"] == "USSR"
    assert sh["decision_player"] == "US"

    root = Path(__file__).resolve().parents[1]
    us_src = (root / "scripts" / "play_vs_steam_ai.py").read_text(encoding="utf-8")
    ussr_src = (root / "scripts" / "play_ussr_vs_steam_ai.py").read_text(encoding="utf-8")
    assert "_is_ussr_phasing_turn" in us_src and "and not _is_ussr_phasing_turn" in us_src
    assert "_is_us_phasing_turn" in ussr_src and "and not _is_us_phasing_turn" in ussr_src
    assert "_is_zero_card_trap_pass" in us_src and "Commit Quagmire Skip" in us_src
    assert "_is_zero_card_trap_pass_u" in ussr_src and "Commit Bear Trap Skip" in ussr_src
    assert "[0.75, 0.03, 0.94, 0.22]" in us_src
    assert "[0.06, 0.03, 0.25, 0.22]" in ussr_src
    assert "Post-US Scoring" in ussr_src
    assert "Auto-committed forced sole USSR CONFIRM_DONE" in us_src
    assert "Auto-committed forced sole US CONFIRM_DONE" in ussr_src
    assert "NORAD* end-of-USSR-AR sync succeeded via Game Log" in us_src


def test_cia_and_lone_gunman_dual_place_influence_event_first_and_ops_first(monkeypatch):
    """Match 185442 T1 AR6 (#26 CIA Created* Event-First) & USSR mirror (#62 Lone Gunman Event-First):
    1) US `_sync_ussr_from_gamelog_lines` on CIA Created* Event-First with TWO `PlaceInfluence(1Ops):`
       blocks (`US+1inSouthKorea[2][1]` then `USSR+1inNorthKorea[O][4]`) must pick USSR's LAST block
       and commit North Korea (#43), NOT US's South Korea (#44)!
    2) USSR `_strip_lone_gunman_ussr_ops` must strip USSR's Event Op for BOTH Ops-First AND Event-First
       `#62 "Lone Gunman"` Game Logs!"""
    import scripts.play_ussr_vs_steam_ai as pvu
    import scripts.play_vs_steam_ai as pvs

    # 1. USSR mirror: _strip_lone_gunman_ussr_ops (both Event-First and Ops-First)
    lg_event_first = [
        "Turn 4, US AR 2",
        '"Lone Gunman"*',
        'Event: "Lone Gunman"*',
        "US reveals Marshall Plan*",
        "Coup (1 Ops):",
        "Target: Angola",
        "USSR Military Ops to 1",
        "Place Influence (1 Ops):",
        "US +1 in Zaire [1][0]",
    ]
    stripped_ef = pvu._strip_lone_gunman_ussr_ops(lg_event_first)
    assert any("Zaire" in ln for ln in stripped_ef), stripped_ef
    assert not any("Angola" in ln or "Coup" in ln for ln in stripped_ef), stripped_ef

    lg_ops_first = [
        "Turn 4, US AR 2",
        '"Lone Gunman"*',
        "Place Influence (1 Ops):",
        "US +1 in Zaire [1][0]",
        'Event: "Lone Gunman"*',
        "US reveals Marshall Plan*",
        "Coup (1 Ops):",
        "Target: Angola",
    ]
    stripped_of = pvu._strip_lone_gunman_ussr_ops(lg_ops_first)
    assert any("Zaire" in ln for ln in stripped_of), stripped_of
    assert not any("Angola" in ln or "Coup" in ln for ln in stripped_of), stripped_of

    # 2. US Match 185442 T1 AR6 exact log: CIA Created* Event-First with two PlaceInfluence blocks & [O][4] OCR
    br = _make_test_bridge()
    br.import_board_state(
        {
            "turn": 1,
            "ar": 6,
            "phase": "ACTION_ROUND",
            "active_side": "USSR",
            "decision_player": "USSR",
            "vp": 1,
            "defcon": 2,
            "countries": {"43": [0, 3], "44": [1, 1], "45": [1, 0]},
            "us_hand": [9, 15],
            "ussr_hand": [26, 25],
            "preserve_existing": False,
        }
    )
    # Advance through USSR playing #26 CIA Created* Event-First + US placing 1 in South Korea (#44)
    # so shadow is now waiting for USSR's own 1 Op (`SELECT_OP_MODE` -> `POINT_NODE`)!
    br.commit_action(25)  # SelectCard #26 CIA Created
    ev_first = next(a for a in br.legal_actions() if "event" in str(a.get("semantic_button", "")))
    br.commit_action(ev_first["flat_action_id"])
    us_inf = next(a for a in br.legal_actions() if "influence" in str(a.get("semantic_button", "")))
    br.commit_action(us_inf["flat_action_id"])
    sk_act = next(a for a in br.legal_actions() if a.get("target_country_id") == 44)
    br.commit_action(sk_act["flat_action_id"])
    assert br.summary()["decision_player"] == "USSR"
    assert br.summary()["decision_type"] == "SELECT_OP_MODE"

    def _fake_req(url: str, payload=None, timeout=10.0):
        if url.endswith("/summary"):
            return br.summary()
        if url.endswith("/legal_actions"):
            return {"actions": br.legal_actions()}
        if url.endswith("/ensure_card_in_hand"):
            return br.ensure_card_in_hand(
                payload["side"], payload["card_id"], force_from_opp=bool(payload.get("force_from_opp", False))
            )
        if url.endswith("/commit_action"):
            return {"record": br.commit_action(payload["flat_action_id"])}
        if url.endswith("/sync_observed_hand"):
            return br.sync_observed_hand(
                payload["side"],
                payload["card_ids"],
                mark_known=bool(payload.get("mark_known", False)),
                preserve_min_size=bool(payload.get("preserve_min_size", False)),
            )
        return {"ok": True}

    def _fake_commit(_u, pred, _lbl):
        for a in br.legal_actions():
            if pred(a):
                return br.commit_action(a["flat_action_id"])
        return None

    monkeypatch.setattr(pvs, "_req", _fake_req)
    monkeypatch.setattr(pvs, "_commit_legal", _fake_commit)
    cia_lines_185442 = [
        "Turn1,USSRAR6",
        "CIA Created*",
        "Event:ClACreated*",
        "USSRrevealsContainment*",
        "PlaceInfluence(1Ops):",
        "US+1inSouthKorea[2][1]",
        "PlaceInfluence(1Ops):",
        "USSR+1inNorthKorea[O][4]",
    ]
    assert pvs._sync_ussr_from_gamelog_lines("http://fake", cia_lines_185442, br.summary()) is True
    # USSR's 1 Op must have gone to North Korea (#43 -> 0/4), NOT South Korea (#44 stays 2/0)!
    assert br.summary()["countries"]["43"] == [0, 4]
    assert br.summary()["countries"]["44"] == [2, 0]





























































































