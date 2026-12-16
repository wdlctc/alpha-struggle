#!/usr/bin/env python3
"""AlphaStruggle Steam Pass & Play External Vision + Mouse/Keyboard Driver & Calibration HUD.

Runs strictly against a local offline Steam Pass & Play (hotseat) window on macOS or Windows:
- Pure external screen capture (mss) + RapidOCR perception + local mouse clicks (pyautogui)
- Backed by an exact C++20 ts_engine Shadow State synced on hand deals & die rolls
- Dry-run preview by default, 4-point affine 84-country calibration wizard, and 1-click Human-Assist fallback

Usage:
    .venv/bin/python scripts/steam_passplay.py --checkpoint runs/h100_v2/latest.pt --port 8770
"""

from __future__ import annotations

import argparse
import io
import json
import platform
import sys
import threading
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_struggle.steam_bridge.calibration import (
    CANONICAL_MAP_COORDS,
    DEFAULT_ANCHOR_COUNTRY_IDS,
    SteamLayoutProfile,
)
from alpha_struggle.steam_bridge.perception import ScreenPerceptor, match_card_title
from alpha_struggle.steam_bridge.shadow_sync import (
    CARDS_BY_ID,
    COUNTRIES_BY_ID,
    ProposedAction,
    RemoteShadowEngineBridge,
    ShadowEngineBridge,
)
from alpha_struggle.steam_bridge.window_io import (
    SafeActuator,
    WindowRect,
    capture_rect_bgr,
    check_os_permissions,
    find_twilight_window,
    focus_window,
    get_primary_monitor_rect,
)


def _default_profile_path() -> Path:
    tag = "mac" if platform.system() == "Darwin" else ("win" if platform.system() == "Windows" else "linux")
    return ROOT / "configs" / f"steam_layout_{tag}.json"


class PassPlayController:
    """Orchestrates screen perception, shadow-engine policy inference, safe actuation, and human-assist fallback."""

    def __init__(
        self,
        checkpoint_path: str | None,
        profile_path: Path,
        obs_features: int = 4,
        device: str = "auto",
        use_mcts: bool = False,
        engine_url: str | None = None,
    ):
        self.lock = threading.Lock()
        self.profile_path = profile_path
        self.profile = SteamLayoutProfile.load(profile_path)
        self.perceptor = ScreenPerceptor()
        self.actuator = SafeActuator(dry_run=True, click_delay=0.06)
        if engine_url:
            self.bridge: Any = RemoteShadowEngineBridge(engine_url)
        else:
            if not checkpoint_path:
                raise ValueError("Either --checkpoint or --engine-url must be provided")
            self.bridge = ShadowEngineBridge(
                checkpoint_path=checkpoint_path,
                obs_features=obs_features,
                device=device,
                use_mcts=use_mcts,
            )

        self.permissions = check_os_permissions()
        self.window_rect: WindowRect | None = find_twilight_window()
        self.last_frame_bgr: np.ndarray | None = None
        self.last_frame_ts: float = 0.0
        self.last_detected_cards: list[dict[str, Any]] = []
        self.last_detected_buttons: dict[str, dict[str, Any]] = {}
        self.last_handoff: dict[str, Any] = {"is_handoff": False}
        self.last_proposal: ProposedAction | None = self.bridge.propose_action()
        self.pending_target: dict[str, Any] | None = None
        self.human_assist: dict[str, Any] | None = None
        self.status_message: str = "Ready (DRY RUN). Capture a Steam screenshot or calibrate 4 map corners."
        self.auto_running: bool = False
        self.step_interval: float = 1.2
        self.event_log: list[str] = []

        self._stop = False
        self._thread = threading.Thread(target=self._auto_loop, daemon=True)
        self._thread.start()

    def _log(self, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.event_log.append(f"[{stamp}] {msg}")
        if len(self.event_log) > 80:
            self.event_log = self.event_log[-80:]

    def refresh_window(self) -> dict[str, Any]:
        with self.lock:
            self.permissions = check_os_permissions()
            self.window_rect = find_twilight_window()
            if self.window_rect:
                self._log(f"Found Steam window: {self.window_rect.title} ({self.window_rect.width}x{self.window_rect.height})")
            else:
                self._log("Twilight Struggle window not detected (open Steam Twilight Struggle in windowed/borderless mode).")
            return {
                "permissions": self.permissions,
                "window": self.window_rect.to_dict() if self.window_rect else None,
            }

    def capture_frame(self, allow_monitor_fallback: bool = False) -> bool:
        with self.lock:
            self.permissions = check_os_permissions()
            fresh_rect = find_twilight_window()
            if fresh_rect is not None:
                self.window_rect = fresh_rect
            rect = self.window_rect
            if rect is None and allow_monitor_fallback:
                rect = get_primary_monitor_rect()
            if rect is None:
                self.status_message = "No Twilight Struggle window found. Launch Steam Twilight Struggle first."
                return False
            if not self.permissions.get("screen_capture_ok", True):
                self.status_message = "macOS Screen Recording permission not granted. Enable it in System Settings first."
                return False
            try:
                self.last_frame_bgr = capture_rect_bgr(rect)
                self.last_frame_ts = time.time()
                self.status_message = f"Captured frame ({self.last_frame_bgr.shape[1]}x{self.last_frame_bgr.shape[0]})."
                return True
            except Exception as exc:
                self.status_message = f"Capture error: {exc}"
                self._log(self.status_message)
                return False

    def load_frame_bytes(self, raw_bytes: bytes) -> bool:
        """Allow uploading/loading a reference Steam screenshot for offline calibration & OCR testing."""
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return False
        with self.lock:
            self.last_frame_bgr = img
            self.last_frame_ts = time.time()
            if self.window_rect is None:
                self.window_rect = WindowRect(0, 0, img.shape[1], img.shape[0], title="Uploaded Screenshot", owner="file")
            self.status_message = f"Loaded reference screenshot ({img.shape[1]}x{img.shape[0]})."
            self._log(self.status_message)
            return True

    def _resolve_target_for_proposal(self, prop: ProposedAction, frame_bgr: np.ndarray | None) -> dict[str, Any]:
        """Map a ShadowEngine ProposedAction to an exact normalized click point [nx, ny] with confidence."""
        intent = prop.ui_intent

        # 1. Country placement / coup / realignment target -> calibrated 84-country coordinate
        if intent == "country" and prop.target_country_id is not None:
            nx, ny = self.profile.get_country_xy(prop.target_country_id)
            calibrated = len(self.profile.calibrated_anchors) >= 3
            return {
                "norm": [nx, ny],
                "source": "calibrated_map" if calibrated else "default_map_guess",
                "confidence": 0.95 if calibrated else 0.55,
                "label": f"Click Country: {prop.target_country_name}",
                "needs_assist": not calibrated,
            }

        # 2. Card selection -> locate card dynamically via hand-tray OCR!
        if intent == "select_card" and prop.target_card_id is not None:
            for c in self.last_detected_cards:
                if int(c["card_id"]) == int(prop.target_card_id):
                    return {
                        "norm": c["click_norm"],
                        "source": "ocr_hand_card",
                        "confidence": float(c["match_score"]),
                        "label": f"Click Card: {prop.target_card_name}",
                        "needs_assist": float(c["match_score"]) < 0.72,
                    }
            return {
                "norm": None,
                "source": "card_not_found_on_screen",
                "confidence": 0.0,
                "label": f"Card '{prop.target_card_name}' not seen in hand tray",
                "needs_assist": True,
            }

        # 3. Play Mode / Op Mode / Confirm / Branch / Roll -> prefer dynamic OCR button text, else profile fallback
        sem_key = prop.semantic_button
        if sem_key in self.last_detected_buttons:
            btn = self.last_detected_buttons[sem_key]
            return {
                "norm": btn["click_norm"],
                "source": f"ocr_button:{btn['ocr_text']}",
                "confidence": float(btn["score"]),
                "label": f"Click Button: {btn['ocr_text']} ({sem_key})",
                "needs_assist": float(btn["score"]) < 0.72,
            }

        if sem_key in self.profile.buttons:
            return {
                "norm": self.profile.buttons[sem_key],
                "source": "profile_button_fallback",
                "confidence": 0.65,
                "label": f"Fallback Button: {sem_key}",
                "needs_assist": intent in ("branch", "region", "defcon"),
            }

        return {
            "norm": None,
            "source": "unmapped_popup",
            "confidence": 0.0,
            "label": f"Exotic prompt ({prop.action_name}) — click in Steam & press Sync",
            "needs_assist": True,
        }

    def scan_current_frame(self) -> dict[str, Any]:
        """Run RapidOCR on hand tray, handoff curtain, and dialog buttons of the current frame."""
        with self.lock:
            if self.last_frame_bgr is None:
                return {"ok": False, "error": "No captured frame yet"}
            frame = self.last_frame_bgr.copy()
            rois = dict(self.profile.rois)

        handoff = self.perceptor.detect_handoff(frame, rois["handoff_banner"])
        cards = [c.to_dict() for c in self.perceptor.detect_hand_cards(frame, rois["hand_tray"])]
        buttons = {k: v.to_dict() for k, v in self.perceptor.detect_buttons(frame, rois["dialog"]).items()}

        with self.lock:
            self.last_handoff = handoff
            self.last_detected_cards = cards
            self.last_detected_buttons = buttons
            self.last_proposal = self.bridge.propose_action()
            if self.last_proposal is not None:
                self.pending_target = self._resolve_target_for_proposal(self.last_proposal, frame)
            else:
                self.pending_target = None
            self._log(f"OCR scan: handoff={handoff['is_handoff']}, cards={len(cards)}, buttons={list(buttons.keys())}")
            return {
                "ok": True,
                "handoff": handoff,
                "cards": cards,
                "buttons": buttons,
            }

    def sync_hand_from_ocr(self, side: str | None = None) -> dict[str, Any]:
        """Synchronize the active side's shadow hand from currently OCR-detected cards."""
        with self.lock:
            if not self.last_detected_cards:
                return {"ok": False, "error": "No cards detected in hand tray. Run OCR Scan first."}
            if side is None:
                ctx_side = self.bridge.summary()["decision_player"]
                side = ctx_side if ctx_side in ("US", "USSR") else "USSR"
            cids = [int(c["card_id"]) for c in self.last_detected_cards]
            res = self.bridge.sync_observed_hand(side, cids)
            self.last_proposal = self.bridge.propose_action()
            if self.last_proposal is not None:
                self.pending_target = self._resolve_target_for_proposal(self.last_proposal, self.last_frame_bgr)
            self.human_assist = None
            self._log(f"Synced {side} hand ({len(cids)} cards): {[c['name'] for c in self.last_detected_cards]}")
            return {"ok": True, "sync": res}

    def sync_hand_manual(self, side: str, raw_spec: str) -> dict[str, Any]:
        """Manual fallback: parse comma-separated card IDs or names and sync `side`'s shadow hand."""
        cids: list[int] = []
        unresolved: list[str] = []
        for tok in [t.strip() for t in raw_spec.split(",") if t.strip()]:
            if tok.isdigit() and 1 <= int(tok) <= 110:
                cids.append(int(tok))
            else:
                m = match_card_title(tok, min_score=0.55)
                if m is not None:
                    cids.append(m[0])
                else:
                    unresolved.append(tok)
        if not cids:
            return {"ok": False, "error": f"Could not resolve any cards from: {raw_spec}"}
        with self.lock:
            res = self.bridge.sync_observed_hand(side, cids)
            self.last_proposal = self.bridge.propose_action()
            if self.last_proposal is not None:
                self.pending_target = self._resolve_target_for_proposal(self.last_proposal, self.last_frame_bgr)
            self.human_assist = None
            self._log(f"Manual sync {side} hand ({len(cids)} cards), unresolved={unresolved}")
            return {"ok": True, "sync": res, "unresolved": unresolved}

    def step_driver(self, execute_click: bool = True) -> dict[str, Any]:
        """Execute one Perception -> Sync -> Propose -> Actuate cycle (pausing cleanly for Human-Assist if uncertain)."""
        # 1. Try fresh capture if a window is attached and permissions allow
        if self.window_rect is not None and self.permissions.get("screen_capture_ok", False):
            self.capture_frame(allow_monitor_fallback=False)

        if self.last_frame_bgr is not None:
            self.scan_current_frame()

        with self.lock:
            # 2. Check if waiting for an external Steam die roll
            roll_info = self.bridge.waiting_for_die_roll()
            if roll_info is not None:
                if self.last_frame_bgr is not None:
                    reading = self.perceptor.detect_die_rolls(
                        self.last_frame_bgr,
                        self.profile.rois["die_log"],
                        needs_two_dice=roll_info["needs_two_dice"],
                    )
                    if not reading.needs_human_assist and reading.roller_die is not None:
                        rec = self.bridge.commit_die_roll(reading.roller_die, reading.opp_die or 0)
                        self.last_proposal = self.bridge.propose_action()
                        self.human_assist = None
                        self._log(f"Auto-read Steam die: {rec['action_name']}")
                        return {"ok": True, "event": "die_auto_committed", "record": rec}
                # Low confidence or no frame -> pause and open 1-click Die Assist
                self.auto_running = False
                self.human_assist = {
                    "kind": "die_roll",
                    "message": f"Read Steam die for {roll_info['roll_type']} ({roll_info['actor']} {roll_info['target_country']})",
                    "roll_info": roll_info,
                }
                self.status_message = self.human_assist["message"]
                return {"ok": False, "needs_assist": True, "assist": self.human_assist}

            # 3. Check Pass & Play handoff curtain ("Pass to US / USSR -> Continue")
            if self.last_handoff.get("is_handoff"):
                btn = self.last_handoff.get("continue_button")
                xy = btn["click_norm"] if btn else self.profile.buttons["handoff_continue"]
                if execute_click and self.window_rect is not None:
                    act = self.actuator.click_norm(self.window_rect, xy[0], xy[1], label="Pass & Play Continue")
                    self._log(f"Handoff screen -> {act}")
                    return {"ok": True, "event": "handoff_clicked", "actuation": act}
                return {"ok": True, "event": "handoff_detected", "target": xy}

            # 4. If new turn for active side and hand hasn't been synced yet, check OCR hand count
            prop = self.bridge.propose_action()
            self.last_proposal = prop
            if prop is None:
                self.auto_running = False
                self.status_message = "Game over or no legal move."
                return {"ok": True, "event": "idle_or_terminal"}

            if self.bridge.synced_turns.get(prop.side, 0) < prop.turn and self.last_detected_cards:
                # Auto-sync if we read a clean full hand (>= 6 cards on Turn 1..10 headline/setup)
                if len(self.last_detected_cards) >= 6:
                    cids = [int(c["card_id"]) for c in self.last_detected_cards]
                    self.bridge.sync_observed_hand(prop.side, cids)
                    prop = self.bridge.propose_action()
                    self.last_proposal = prop
                    if prop is None:
                        return {"ok": True, "event": "idle"}

            target = self._resolve_target_for_proposal(prop, self.last_frame_bgr)
            self.pending_target = target

            if target["needs_assist"] or target["norm"] is None:
                self.auto_running = False
                self.human_assist = {
                    "kind": "confirm_action",
                    "message": f"Low-confidence UI target for [{prop.side}] {prop.action_name} ({target['source']}). Click it in Steam, then press 'Commit & Continue'.",
                    "proposal": prop.to_dict(),
                    "target": target,
                }
                self.status_message = self.human_assist["message"]
                return {"ok": False, "needs_assist": True, "assist": self.human_assist}

            # 5. Actuate click (or preview in DRY RUN) and commit to shadow engine
            nx, ny = target["norm"]
            act_ev = None
            if execute_click and self.window_rect is not None:
                if not self.actuator.dry_run and not self.permissions.get("accessibility_ok", True):
                    self.auto_running = False
                    self.status_message = "macOS Accessibility permission missing — switched to pause."
                    return {"ok": False, "error": self.status_message}
                act_ev = self.actuator.click_norm(self.window_rect, nx, ny, label=target["label"])

            rec = None
            if not self.actuator.dry_run:
                rec = self.bridge.commit_action(prop.flat_action_id)
                self.last_proposal = self.bridge.propose_action()
                self._log(f"Executed & committed: [{prop.side}] {prop.action_name}")
            else:
                self._log(f"[DRY RUN] Would click {target['label']} at ({nx:.3f}, {ny:.3f}) for {prop.action_name}")

            self.human_assist = None
            return {"ok": True, "event": "stepped", "actuation": act_ev, "commit": rec}

    def _auto_loop(self) -> None:
        while not self._stop:
            if self.auto_running:
                try:
                    self.step_driver(execute_click=True)
                except Exception:
                    traceback.print_exc()
                    self.auto_running = False
                time.sleep(max(0.35, self.step_interval))
            else:
                time.sleep(0.15)

    def render_raw_jpeg(self) -> bytes | None:
        with self.lock:
            if self.last_frame_bgr is None:
                return None
            img = self.last_frame_bgr.copy()
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=90)
        return buf.getvalue()

    def ocr_full_frame(self) -> dict[str, Any]:
        with self.lock:
            if self.last_frame_bgr is None:
                return {"ok": False, "error": "No captured frame yet", "items": []}
            frame = self.last_frame_bgr.copy()
        h, w = frame.shape[:2]
        boxes = self.perceptor.ocr_roi(frame, [0.0, 0.0, 1.0, 1.0])
        items = [
            {
                "text": b.text,
                "conf": round(float(b.score), 3),
                "center_norm": [round(float(b.center_norm[0]), 4), round(float(b.center_norm[1]), 4)],
                "bbox_norm": [round(float(v), 4) for v in b.bbox_norm],
            }
            for b in boxes
        ]
        return {"ok": True, "size": [w, h], "items": items}

    def render_annotated_jpeg(self, show_map_dots: bool = True, show_rois: bool = True) -> bytes:
        with self.lock:
            if self.last_frame_bgr is None:
                # Render a crisp placeholder canvas explaining how to capture / upload a Steam screenshot
                canvas = np.full((620, 1000, 3), (20, 15, 10), dtype=np.uint8)
                cv2.putText(canvas, "AlphaStruggle Steam Pass & Play Bridge", (175, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (240, 220, 180), 2)
                cv2.putText(canvas, "1. Open Steam Twilight Struggle (Local Pass & Play)", (205, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 195, 215), 1)
                cv2.putText(canvas, "2. Click 'Detect Window' + 'Capture Steam Frame' (or Upload Screenshot)", (130, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 195, 215), 1)
                cv2.putText(canvas, "3. Calibrate 4 corner countries -> Enable Dry-Run / Armed self-play", (155, 385), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (130, 220, 160), 1)
                img = canvas
            else:
                img = self.last_frame_bgr.copy()

            h, w = img.shape[:2]
            if show_rois:
                roi_colors = {
                    "hand_tray": (255, 180, 60),
                    "handoff_banner": (220, 100, 255),
                    "dialog": (80, 210, 255),
                    "die_log": (120, 140, 160),
                }
                for rname, roi in self.profile.rois.items():
                    if rname not in roi_colors:
                        continue
                    x0, y0 = int(roi[0] * w), int(roi[1] * h)
                    x1, y1 = int(roi[2] * w), int(roi[3] * h)
                    col = roi_colors[rname]
                    cv2.rectangle(img, (x0, y0), (x1, y1), col, 1)
                    cv2.putText(img, rname, (x0 + 4, max(14, y0 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)

            if show_map_dots:
                anchor_set = set(self.profile.calibrated_anchors.keys())
                for cid_str, (nx, ny) in self.profile.countries.items():
                    px, py = int(nx * w), int(ny * h)
                    is_anchor = cid_str in anchor_set
                    col = (0, 255, 128) if is_anchor else (255, 150, 80)
                    rad = 6 if is_anchor else 3
                    cv2.circle(img, (px, py), rad, col, -1)
                    if is_anchor:
                        cname = COUNTRIES_BY_ID.get(int(cid_str), {}).get("name", cid_str)
                        cv2.putText(img, cname, (px + 8, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 128), 1)

            # Draw OCR-detected hand cards
            for c in self.last_detected_cards:
                bx0, by0, bx1, by1 = c["bbox_norm"]
                cv2.rectangle(img, (int(bx0 * w), int(by0 * h)), (int(bx1 * w), int(by1 * h)), (80, 255, 140), 2)
                cv2.putText(img, f"{c['name']} ({c['match_score']:.2f})", (int(bx0 * w), max(14, int(by0 * h) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 255, 140), 1)

            # Draw pending click target crosshair
            if self.pending_target and self.pending_target.get("norm"):
                tx, ty = self.pending_target["norm"]
                px, py = int(tx * w), int(ty * h)
                cv2.circle(img, (px, py), 16, (0, 220, 255), 3)
                cv2.line(img, (px - 22, py), (px + 22, py), (0, 220, 255), 2)
                cv2.line(img, (px, py - 22), (px, py + 22), (0, 220, 255), 2)
                lbl = self.pending_target.get("label", "TARGET")
                (tw, _th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                lx = max(8, min(w - tw - 10, px - tw // 2))
                ly = max(22, py - 22)
                cv2.putText(img, lbl, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=84)
        return buf.getvalue()

    def get_state(self) -> dict[str, Any]:
        with self.lock:
            return {
                "permissions": self.permissions,
                "window": self.window_rect.to_dict() if self.window_rect else None,
                "dry_run": self.actuator.dry_run,
                "auto_running": self.auto_running,
                "status": self.status_message,
                "profile_path": str(self.profile_path),
                "calibrated_anchor_count": len(self.profile.calibrated_anchors),
                "default_anchors": [
                    {"id": cid, "name": COUNTRIES_BY_ID[cid]["name"]}
                    for cid in DEFAULT_ANCHOR_COUNTRY_IDS
                ],
                "shadow": self.bridge.summary(),
                "proposal": self.last_proposal.to_dict() if self.last_proposal else None,
                "pending_target": self.pending_target,
                "detected_cards": self.last_detected_cards,
                "detected_buttons": self.last_detected_buttons,
                "handoff": self.last_handoff,
                "human_assist": self.human_assist,
                "frame_ts": self.last_frame_ts,
                "log": self.event_log[-18:],
            }


HTML_HUD = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AlphaStruggle — Steam Pass & Play Vision Driver</title>
<style>
  :root { --bg:#090d16; --panel:#111827; --panel2:#172133; --border:#26344d; --text:#e2e8f0; --muted:#94a3b8; --blue:#3b82f6; --red:#ef4444; --green:#10b981; --gold:#f59e0b; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); height:100vh; display:flex; flex-direction:column; overflow:hidden; }
  header { background:linear-gradient(90deg,#0f172a,#1e1b4b 55%,#1f1116); border-bottom:1px solid var(--border); padding:8px 14px; display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
  .title { font-weight:800; font-size:14px; margin-right:8px; }
  .pill { font-size:11px; font-weight:700; padding:2px 8px; border-radius:999px; }
  .pill.ok { background:#065f46; color:#a7f3d0; }
  .pill.warn { background:#92400e; color:#fde68a; }
  .pill.danger { background:#991b1b; color:#fecaca; }
  button, select, input { background:#1e293b; color:var(--text); border:1px solid #334155; border-radius:6px; padding:5px 9px; font-size:12px; cursor:pointer; }
  button:hover { background:#334155; }
  button.primary { background:#2563eb; border-color:#3b82f6; font-weight:600; }
  button.arm { background:#b91c1c; border-color:#ef4444; font-weight:700; }
  button.stop { background:#dc2626; border-color:#f87171; font-weight:800; }
  button.good { background:#047857; border-color:#10b981; font-weight:600; }
  .main { flex:1; display:grid; grid-template-columns:1fr 410px; min-height:0; }
  .stage { position:relative; background:#050810; display:flex; flex-direction:column; min-height:0; overflow:hidden; }
  .toolbar { background:var(--panel); border-bottom:1px solid var(--border); padding:6px 12px; display:flex; gap:8px; align-items:center; flex-wrap:wrap; font-size:12px; }
  .img-wrap { flex:1; display:flex; align-items:center; justify-content:center; padding:8px; overflow:hidden; position:relative; }
  #frame-img { max-width:100%; max-height:100%; border:1px solid var(--border); border-radius:6px; cursor:crosshair; }
  .status-bar { background:var(--panel); border-top:1px solid var(--border); padding:6px 12px; font-size:12px; color:#cbd5e1; display:flex; justify-content:space-between; }
  .sidebar { background:var(--panel); border-left:1px solid var(--border); padding:10px; overflow-y:auto; display:flex; flex-direction:column; gap:10px; }
  .box { background:var(--panel2); border:1px solid var(--border); border-radius:8px; padding:9px 10px; }
  .box h3 { font-size:11px; text-transform:uppercase; color:var(--muted); margin-bottom:6px; display:flex; justify-content:space-between; letter-spacing:0.5px; }
  .assist-box { border:1px solid var(--gold); background:rgba(245,158,11,0.12); }
  .die-row { display:flex; gap:5px; margin-top:6px; flex-wrap:wrap; }
  .die-btn { width:34px; height:30px; font-weight:800; background:#1e293b; }
  .die-btn.sel { background:#f59e0b; color:#111; }
  .cand { margin-bottom:4px; font-size:11.5px; }
  .cand-bar-bg { height:5px; background:#0f172a; border-radius:4px; overflow:hidden; margin-top:2px; }
  .cand-bar { height:100%; background:#3b82f6; }
  .cand.chosen .cand-bar { background:#10b981; }
  .chip { display:inline-block; background:#1e293b; border:1px solid #334155; border-radius:4px; padding:2px 6px; font-size:11px; margin:2px; }
  .log { max-height:140px; overflow-y:auto; font-family:ui-monospace,SFMono-Regular,monospace; font-size:10.5px; color:#cbd5e1; }
  .perm-warn { background:rgba(239,68,68,0.14); border:1px solid #ef4444; border-radius:6px; padding:7px 9px; font-size:11.5px; color:#fecaca; line-height:1.45; }
</style>
</head>
<body>
<header>
  <span class="title">AlphaStruggle — Steam Pass &amp; Play Vision Driver</span>
  <span id="os-pill" class="pill ok">OS</span>
  <span id="sc-pill" class="pill warn">Screen</span>
  <span id="ax-pill" class="pill warn">Mouse</span>
  <span id="win-pill" class="pill warn">Window: None</span>
  <div style="margin-left:auto; display:flex; gap:6px; flex-wrap:wrap;">
    <button onclick="apiPost('/api/detect')">Detect Window</button>
    <button class="primary" onclick="apiPost('/api/capture')">Capture Steam Frame</button>
    <button onclick="apiPost('/api/scan')">OCR Scan</button>
    <button id="dry-btn" onclick="toggleDryRun()">Mode: DRY RUN</button>
    <button id="auto-btn" class="good" onclick="toggleAuto()">Start Auto</button>
    <button onclick="apiPost('/api/step')">Step Once</button>
    <button class="stop" onclick="apiPost('/api/stop')">STOP</button>
  </div>
</header>

<div class="main">
  <div class="stage">
    <div class="toolbar">
      <strong>4-Point Map Calibration:</strong>
      <button id="cal-btn" onclick="startCalWizard()">Start 4-Corner Wizard</button>
      <span id="cal-prompt" style="color:#f59e0b"></span>
      <button onclick="saveProfile()">Save Profile</button>
      <label style="margin-left:auto; display:flex; align-items:center; gap:5px; cursor:pointer;">
        Upload Test Screenshot:
        <input type="file" accept="image/*" onchange="uploadScreenshot(this)" style="width:170px; padding:2px;" />
      </label>
    </div>
    <div class="img-wrap">
      <img id="frame-img" src="/api/frame.jpg" onclick="onFrameClick(event)" alt="Steam Capture" />
    </div>
    <div class="status-bar">
      <span id="status-msg">Initializing...</span>
      <span id="anchor-lbl">Anchors: 0/4</span>
    </div>
  </div>

  <div class="sidebar">
    <div id="perm-box" class="perm-warn" style="display:none;"></div>

    <div id="assist-box" class="box assist-box" style="display:none;">
      <h3><span>Human-Assist Fallback</span><span style="color:#fbbf24">PAUSED</span></h3>
      <div id="assist-msg" style="font-size:12px; margin-bottom:6px;"></div>
      <div id="die-assist" style="display:none;">
        <div style="font-size:11px; color:#cbd5e1;">Roller Die (1–6):</div>
        <div class="die-row" id="die-row-1"></div>
        <div id="die-row-2-wrap" style="display:none; margin-top:5px;">
          <div style="font-size:11px; color:#cbd5e1;">Opponent Die (1–6):</div>
          <div class="die-row" id="die-row-2"></div>
        </div>
        <button class="good" style="margin-top:7px;" onclick="submitDie()">Commit Die Roll</button>
      </div>
      <div id="action-assist" style="display:none; margin-top:6px;">
        <button class="good" onclick="apiPost('/api/commit_manual')">I Clicked It in Steam → Sync &amp; Continue</button>
      </div>
    </div>

    <div class="box">
      <h3><span>Shadow Engine State</span><span id="sh-phase"></span></h3>
      <div id="sh-meta" style="font-size:12px; line-height:1.6;"></div>
      <div style="margin-top:6px; display:flex; gap:6px; flex-wrap:wrap;">
        <button onclick="apiPost('/api/sync_hand')">Sync Hand from OCR</button>
        <button onclick="apiPost('/api/reset')">Reset Shadow Game</button>
      </div>
      <div style="margin-top:6px; display:flex; gap:4px;">
        <select id="manual-side"><option value="USSR">USSR</option><option value="US">US</option></select>
        <input id="manual-cards" placeholder="Card names/IDs comma-sep" style="flex:1;" />
        <button onclick="manualHandSync()">Set</button>
      </div>
    </div>

    <div class="box">
      <h3><span>AlphaStruggle v2 Proposal</span><span id="win-prob"></span></h3>
      <div id="prop-title" style="font-weight:700; font-size:12.5px; color:#60a5fa; margin-bottom:4px;">—</div>
      <div id="prop-target" style="font-size:11px; color:#94a3b8; margin-bottom:6px;"></div>
      <div id="cand-list"></div>
    </div>

    <div class="box">
      <h3><span>OCR Detected Hand Cards</span><span id="ocr-cnt">0</span></h3>
      <div id="ocr-cards"></div>
    </div>

    <div class="box">
      <h3><span>Event Log</span></h3>
      <div id="log-box" class="log"></div>
    </div>
  </div>
</div>

<script>
let STATE = null;
let CAL_QUEUE = [];
let CAL_CLICKED = {};
let SEL_DIE_1 = 0, SEL_DIE_2 = 0;
let LAST_TS = 0;

async function apiPost(url, bodyObj) {
  const opts = { method: "POST" };
  if (bodyObj !== undefined) {
    opts.headers = { "Content-Type": "application/json" };
    opts.body = JSON.stringify(bodyObj);
  }
  const r = await fetch(url, opts);
  await poll(true);
  return r.json();
}

function toggleDryRun() {
  apiPost("/api/dry_run", { dry_run: !(STATE && STATE.dry_run) });
}
function toggleAuto() {
  apiPost("/api/auto", { auto: !(STATE && STATE.auto_running) });
}
function saveProfile() {
  apiPost("/api/save_profile");
}
function manualHandSync() {
  const side = document.getElementById("manual-side").value;
  const spec = document.getElementById("manual-cards").value;
  if (spec.trim()) apiPost("/api/sync_hand_manual", { side, spec });
}

function startCalWizard() {
  if (!STATE || !STATE.default_anchors) return;
  CAL_QUEUE = STATE.default_anchors.slice();
  CAL_CLICKED = {};
  updateCalPrompt();
}
function updateCalPrompt() {
  const el = document.getElementById("cal-prompt");
  if (CAL_QUEUE.length === 0) { el.textContent = ""; return; }
  el.textContent = `Click on Steam Map: ${CAL_QUEUE[0].name} (${Object.keys(CAL_CLICKED).length + 1}/4)`;
}

async function onFrameClick(ev) {
  if (CAL_QUEUE.length === 0) return;
  const img = document.getElementById("frame-img");
  const rect = img.getBoundingClientRect();
  const nx = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
  const cur = CAL_QUEUE.shift();
  CAL_CLICKED[cur.id] = [nx, ny];
  updateCalPrompt();
  if (CAL_QUEUE.length === 0) {
    await apiPost("/api/calibrate_anchors", { anchors: CAL_CLICKED });
    document.getElementById("cal-prompt").textContent = "All 84 countries projected! Review dots & click Save Profile.";
  }
}

async function uploadScreenshot(input) {
  const file = input.files[0];
  if (!file) return;
  const buf = await file.arrayBuffer();
  await fetch("/api/upload_frame", { method: "POST", body: buf });
  await poll(true);
}

function buildDieButtons() {
  for (const [id, setter] of [["die-row-1", v => { SEL_DIE_1 = v; renderDieSelection(); }], ["die-row-2", v => { SEL_DIE_2 = v; renderDieSelection(); }]]) {
    const el = document.getElementById(id);
    el.innerHTML = "";
    for (let d = 1; d <= 6; d++) {
      const b = document.createElement("button");
      b.className = "die-btn";
      b.textContent = String(d);
      b.onclick = () => setter(d);
      el.appendChild(b);
    }
  }
}
function renderDieSelection() {
  document.querySelectorAll("#die-row-1 .die-btn").forEach((b, i) => b.classList.toggle("sel", i + 1 === SEL_DIE_1));
  document.querySelectorAll("#die-row-2 .die-btn").forEach((b, i) => b.classList.toggle("sel", i + 1 === SEL_DIE_2));
}
async function submitDie() {
  if (!SEL_DIE_1) return;
  await apiPost("/api/commit_die", { roller_die: SEL_DIE_1, opp_die: SEL_DIE_2 });
  SEL_DIE_1 = 0; SEL_DIE_2 = 0; renderDieSelection();
}

function render(s) {
  STATE = s;
  const p = s.permissions;
  document.getElementById("os-pill").textContent = p.os;
  const sc = document.getElementById("sc-pill");
  sc.textContent = p.screen_capture_ok ? "Screen: OK" : "Screen: Denied";
  sc.className = "pill " + (p.screen_capture_ok ? "ok" : "danger");
  const ax = document.getElementById("ax-pill");
  ax.textContent = p.accessibility_ok ? "Mouse: OK" : "Mouse: Denied";
  ax.className = "pill " + (p.accessibility_ok ? "ok" : "danger");

  const wp = document.getElementById("win-pill");
  if (s.window) {
    wp.textContent = `Window: ${s.window.width}x${s.window.height}`;
    wp.className = "pill ok";
  } else {
    wp.textContent = "Window: Not Found";
    wp.className = "pill warn";
  }

  const pBox = document.getElementById("perm-box");
  if (p.instructions && p.instructions.length) {
    pBox.style.display = "block";
    pBox.innerHTML = "<strong>macOS Permission Needed:</strong><br/>" + p.instructions.map(x => "• " + x).join("<br/>");
  } else {
    pBox.style.display = "none";
  }

  const dryBtn = document.getElementById("dry-btn");
  dryBtn.textContent = s.dry_run ? "Mode: DRY RUN" : "Mode: ARMED (LIVE CLICK)";
  dryBtn.className = s.dry_run ? "" : "arm";
  document.getElementById("auto-btn").textContent = s.auto_running ? "Pause Auto" : "Start Auto";
  document.getElementById("status-msg").textContent = s.status;
  document.getElementById("anchor-lbl").textContent = `Anchors: ${s.calibrated_anchor_count}/4`;

  // Shadow state
  const sh = s.shadow;
  document.getElementById("sh-phase").textContent = `T${sh.turn} AR${sh.ar} · ${sh.phase}`;
  document.getElementById("sh-meta").innerHTML =
    `Turn to Act: <strong>${sh.decision_player}</strong> (${sh.decision_type}) · DEFCON <strong>${sh.defcon}</strong> · VP <strong>${sh.vp}</strong><br/>` +
    `Synced Turns: US=T${sh.synced_turns.US}, USSR=T${sh.synced_turns.USSR} · Step #${sh.step}`;

  // Proposal
  const prop = s.proposal;
  if (prop) {
    document.getElementById("prop-title").textContent = `[${prop.side}] ${prop.action_name}`;
    document.getElementById("win-prob").textContent = `${(prop.us_win_prob * 100).toFixed(1)}% US`;
    const tgt = s.pending_target;
    document.getElementById("prop-target").textContent = tgt
      ? `Target: ${tgt.label} (${tgt.source}, conf=${tgt.confidence})`
      : "No target computed yet (run OCR Scan).";
    document.getElementById("cand-list").innerHTML = (prop.top_candidates || []).map(c => `
      <div class="cand ${c.chosen ? 'chosen' : ''}">
        <div style="display:flex; justify-content:space-between;"><span>${c.name}</span><span>${(c.prob*100).toFixed(1)}%</span></div>
        <div class="cand-bar-bg"><div class="cand-bar" style="width:${(c.prob*100).toFixed(1)}%"></div></div>
      </div>
    `).join("");
  } else {
    document.getElementById("prop-title").textContent = sh.waiting_for_die ? "Waiting for Steam Die Roll" : "—";
  }

  // Human-assist card
  const ha = s.human_assist;
  const aBox = document.getElementById("assist-box");
  if (ha) {
    aBox.style.display = "block";
    document.getElementById("assist-msg").textContent = ha.message;
    document.getElementById("die-assist").style.display = ha.kind === "die_roll" ? "block" : "none";
    document.getElementById("die-row-2-wrap").style.display = (ha.roll_info && ha.roll_info.needs_two_dice) ? "block" : "none";
    document.getElementById("action-assist").style.display = ha.kind === "confirm_action" ? "block" : "none";
  } else {
    aBox.style.display = "none";
  }

  // OCR cards
  document.getElementById("ocr-cnt").textContent = String((s.detected_cards || []).length);
  document.getElementById("ocr-cards").innerHTML = (s.detected_cards || []).map(c =>
    `<span class="chip">#${c.card_id} ${c.name} (${Math.round(c.match_score*100)}%)</span>`
  ).join("") || `<span style="font-size:11px; color:#64748b;">No cards scanned yet</span>`;

  document.getElementById("log-box").innerHTML = (s.log || []).slice().reverse().map(l => `<div>${l}</div>`).join("");

  if (s.frame_ts !== LAST_TS) {
    LAST_TS = s.frame_ts;
    document.getElementById("frame-img").src = `/api/frame.jpg?t=${Date.now()}`;
  }
}

async function poll(forceImg) {
  try {
    const r = await fetch("/api/state");
    const s = await r.json();
    render(s);
    if (forceImg) document.getElementById("frame-img").src = `/api/frame.jpg?t=${Date.now()}`;
  } catch (e) {}
}

buildDieButtons();
poll(true);
setInterval(() => poll(false), 750);
</script>
</body>
</html>
"""


def make_handler(ctrl: PassPlayController):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def _send_json(self, obj: Any) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = HTML_HUD.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/state":
                self._send_json(ctrl.get_state())
            elif parsed.path == "/api/frame.jpg":
                jpg = ctrl.render_annotated_jpeg()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
            elif parsed.path == "/api/raw_frame.jpg":
                jpg = ctrl.render_raw_jpeg()
                if jpg is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                else:
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/detect":
                self._send_json(ctrl.refresh_window())
            elif parsed.path == "/api/capture":
                ok = ctrl.capture_frame(allow_monitor_fallback=False)
                self._send_json({"ok": ok})
            elif parsed.path == "/api/scan":
                self._send_json(ctrl.scan_current_frame())
            elif parsed.path == "/api/step":
                self._send_json(ctrl.step_driver(execute_click=True))
            elif parsed.path == "/api/stop":
                with ctrl.lock:
                    ctrl.auto_running = False
                    ctrl.actuator.dry_run = True
                    ctrl.status_message = "EMERGENCY STOP pressed — Auto paused & switched to DRY RUN."
                self._send_json({"ok": True})
            elif parsed.path == "/api/dry_run":
                data = self._read_json()
                with ctrl.lock:
                    ctrl.actuator.dry_run = bool(data.get("dry_run", True))
                    ctrl.status_message = f"Actuator mode: {'DRY RUN (preview)' if ctrl.actuator.dry_run else 'ARMED (live clicks)'}"
                self._send_json({"dry_run": ctrl.actuator.dry_run})
            elif parsed.path == "/api/auto":
                data = self._read_json()
                with ctrl.lock:
                    ctrl.auto_running = bool(data.get("auto", False))
                self._send_json({"auto_running": ctrl.auto_running})
            elif parsed.path == "/api/calibrate_anchors":
                data = self._read_json()
                raw_anchors = data.get("anchors", {})
                anchors = {int(k): (float(v[0]), float(v[1])) for k, v in raw_anchors.items()}
                with ctrl.lock:
                    ctrl.profile.apply_anchors(anchors)
                    ctrl.status_message = f"Affine calibration applied ({len(anchors)} anchors -> 84 countries projected)."
                    ctrl._log(ctrl.status_message)
                self._send_json({"ok": True, "anchors": len(anchors)})
            elif parsed.path == "/api/save_profile":
                with ctrl.lock:
                    ctrl.profile.save(ctrl.profile_path)
                    ctrl.status_message = f"Saved layout profile to {ctrl.profile_path}"
                    ctrl._log(ctrl.status_message)
                self._send_json({"ok": True, "path": str(ctrl.profile_path)})
            elif parsed.path == "/api/sync_hand":
                self._send_json(ctrl.sync_hand_from_ocr())
            elif parsed.path == "/api/sync_hand_manual":
                data = self._read_json()
                self._send_json(ctrl.sync_hand_manual(str(data.get("side", "USSR")), str(data.get("spec", ""))))
            elif parsed.path == "/api/commit_die":
                data = self._read_json()
                with ctrl.lock:
                    rec = ctrl.bridge.commit_die_roll(int(data["roller_die"]), int(data.get("opp_die", 0)))
                    ctrl.last_proposal = ctrl.bridge.propose_action()
                    ctrl.human_assist = None
                    ctrl._log(f"Human-Assist die committed: {rec['action_name']}")
                self._send_json({"ok": True, "record": rec})
            elif parsed.path == "/api/commit_manual":
                with ctrl.lock:
                    if ctrl.last_proposal is not None:
                        rec = ctrl.bridge.commit_action(ctrl.last_proposal.flat_action_id)
                        ctrl.last_proposal = ctrl.bridge.propose_action()
                        ctrl.human_assist = None
                        ctrl._log(f"Human-Assist action committed: {rec['action_name']}")
                        self._send_json({"ok": True, "record": rec})
                    else:
                        self._send_json({"ok": False, "error": "No pending proposal"})
            elif parsed.path == "/api/reset":
                with ctrl.lock:
                    ctrl.bridge.reset()
                    ctrl.last_proposal = ctrl.bridge.propose_action()
                    ctrl.human_assist = None
                    ctrl.status_message = "Shadow game reset to Turn 1 Setup."
                self._send_json({"ok": True})
            elif parsed.path == "/api/upload_frame":
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n) if n > 0 else b""
                ok = ctrl.load_frame_bytes(raw)
                self._send_json({"ok": ok})
            elif parsed.path == "/api/ocr_full":
                self._send_json(ctrl.ocr_full_frame())
            elif parsed.path == "/api/focus":
                with ctrl.lock:
                    if ctrl.window_rect is None:
                        ctrl.window_rect = find_twilight_window()
                    ok = focus_window(ctrl.window_rect) if ctrl.window_rect else False
                self._send_json({"ok": ok})
            elif parsed.path == "/api/click_norm":
                data = self._read_json()
                nx = float(data["nx"])
                ny = float(data["ny"])
                label = str(data.get("label", "api_click"))
                clicks = int(data.get("clicks", 1))
                with ctrl.lock:
                    ctrl.permissions = check_os_permissions()
                    fresh_rect = find_twilight_window()
                    if fresh_rect is not None:
                        ctrl.window_rect = fresh_rect
                    if ctrl.window_rect is None:
                        self._send_json({"ok": False, "error": "No Twilight Struggle window found"})
                        return
                    if not ctrl.actuator.dry_run and not ctrl.permissions.get("accessibility_ok", True):
                        msg = "macOS Accessibility permission not granted. Enable it in System Settings -> Privacy & Security -> Accessibility."
                        ctrl.status_message = msg
                        ctrl._log(msg)
                        self._send_json({"ok": False, "error": msg})
                        return
                    try:
                        ev = ctrl.actuator.click_norm(ctrl.window_rect, nx, ny, label=label, clicks=clicks)
                    except Exception as exc:
                        err_code = "pyautogui_failsafe" if type(exc).__name__ == "FailSafeException" else str(exc)
                        ctrl._log(f"API click aborted ({err_code})")
                        self._send_json({"ok": False, "error": err_code})
                        return
                    ctrl._log(f"API click {label}: ({nx:.3f}, {ny:.3f}) dry_run={ctrl.actuator.dry_run}")
                self._send_json({"ok": True, "event": ev})
            elif parsed.path == "/api/drag_norm":
                data = self._read_json()
                src_nx = float(data["src_nx"])
                src_ny = float(data["src_ny"])
                dst_nx = float(data["dst_nx"])
                dst_ny = float(data["dst_ny"])
                label = str(data.get("label", "api_drag"))
                duration = float(data.get("duration", 0.30))
                with ctrl.lock:
                    ctrl.permissions = check_os_permissions()
                    fresh_rect = find_twilight_window()
                    if fresh_rect is not None:
                        ctrl.window_rect = fresh_rect
                    if ctrl.window_rect is None:
                        self._send_json({"ok": False, "error": "No Twilight Struggle window found"})
                        return
                    if not ctrl.actuator.dry_run and not ctrl.permissions.get("accessibility_ok", True):
                        msg = "macOS Accessibility permission not granted. Enable it in System Settings -> Privacy & Security -> Accessibility."
                        ctrl.status_message = msg
                        ctrl._log(msg)
                        self._send_json({"ok": False, "error": msg})
                        return
                    try:
                        ev = ctrl.actuator.drag_norm(
                            ctrl.window_rect,
                            src_nx,
                            src_ny,
                            dst_nx,
                            dst_ny,
                            label=label,
                            duration=duration,
                        )
                    except Exception as exc:
                        err_code = "pyautogui_failsafe" if type(exc).__name__ == "FailSafeException" else str(exc)
                        ctrl._log(f"API drag aborted ({err_code})")
                        self._send_json({"ok": False, "error": err_code})
                        return
                    ctrl._log(f"API drag {label}: ({src_nx:.3f},{src_ny:.3f})->({dst_nx:.3f},{dst_ny:.3f}) dry_run={ctrl.actuator.dry_run}")
                self._send_json({"ok": True, "event": ev})
            elif parsed.path == "/api/update_profile":
                data = self._read_json()
                with ctrl.lock:
                    if "rois" in data:
                        ctrl.profile.rois.update(data["rois"])
                    if "buttons" in data:
                        ctrl.profile.buttons.update(data["buttons"])
                    if "countries" in data:
                        ctrl.profile.countries.update(data["countries"])
                    ctrl.profile.save(ctrl.profile_path)
                    ctrl._log(f"Updated & saved layout profile to {ctrl.profile_path}")
                self._send_json({"ok": True})
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description="AlphaStruggle Steam Pass & Play Vision Driver")
    p.add_argument("--checkpoint", type=str, default=None, help="Local .pt checkpoint or hf:<rung_id>")
    p.add_argument("--engine-url", type=str, default=None, help="Remote ShadowEngineBridge RPC URL (e.g. http://127.0.0.1:8771)")
    p.add_argument("--profile", type=str, default=str(_default_profile_path()))
    p.add_argument("--obs-features", type=int, default=4)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--mcts", action="store_true", help="Enable IS-MCTS 16 sims instead of Greedy")
    args = p.parse_args()
    if not args.checkpoint and not args.engine_url:
        p.error("Provide either --checkpoint or --engine-url")

    ctrl = PassPlayController(
        checkpoint_path=args.checkpoint,
        profile_path=Path(args.profile),
        obs_features=args.obs_features,
        device=args.device,
        use_mcts=args.mcts,
        engine_url=args.engine_url,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(ctrl))
    print(f"[steam_passplay] Serving Steam Pass & Play Driver at http://{args.host}:{args.port} (device={ctrl.bridge.device})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
