"""Cross-platform window discovery, screen capture, and safe GUI actuation (macOS & Windows).

Designed strictly for local offline Steam Pass & Play (hotseat) mode:
- Never modifies or injects into game binaries.
- Never bypasses OS permissions; clearly reports missing macOS Accessibility / Screen Recording grants.
- Uses normalized window coordinates (0..1) so profiles transfer across window sizes & DPI scales.
"""

from __future__ import annotations

import ctypes
import platform
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class WindowRect:
    x: int
    y: int
    width: int
    height: int
    title: str = ""
    owner: str = ""
    scale: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def norm_to_screen(self, nx: float, ny: float) -> tuple[int, int]:
        sx = int(round(self.x + float(nx) * self.width))
        sy = int(round(self.y + float(ny) * self.height))
        return sx, sy

    def roi_to_pixels(self, roi: list[float] | tuple[float, float, float, float], img_w: int, img_h: int) -> tuple[int, int, int, int]:
        x0 = max(0, min(img_w - 1, int(round(roi[0] * img_w))))
        y0 = max(0, min(img_h - 1, int(round(roi[1] * img_h))))
        x1 = max(x0 + 1, min(img_w, int(round(roi[2] * img_w))))
        y1 = max(y0 + 1, min(img_h, int(round(roi[3] * img_h))))
        return x0, y0, x1, y1


def check_os_permissions() -> dict[str, Any]:
    """Check OS-level permissions needed for screen capture & local mouse/keyboard control."""
    sys_name = platform.system()
    info: dict[str, Any] = {
        "os": sys_name,
        "python": sys.version.split()[0],
        "screen_capture_ok": True,
        "accessibility_ok": True,
        "instructions": [],
    }
    if sys_name == "Darwin":
        try:
            import Quartz

            sc_ok = bool(Quartz.CGPreflightScreenCaptureAccess())
        except Exception:
            sc_ok = False
        try:
            app_svc = ctypes.CDLL(
                "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
            )
            app_svc.AXIsProcessTrusted.restype = ctypes.c_bool
            ax_ok = bool(app_svc.AXIsProcessTrusted())
        except Exception:
            ax_ok = False

        info["screen_capture_ok"] = sc_ok
        info["accessibility_ok"] = ax_ok
        if not sc_ok:
            info["instructions"].append(
                "macOS Screen Recording permission required: System Settings -> Privacy & Security -> Screen & System Audio Recording -> enable your terminal/IDE host app, then restart it."
            )
        if not ax_ok:
            info["instructions"].append(
                "macOS Accessibility permission required for mouse clicks: System Settings -> Privacy & Security -> Accessibility -> enable your terminal/IDE host app."
            )
    elif sys_name == "Windows":
        try:
            # Make process DPI-aware so GetClientRect & mouse coordinates match physical pixels
            ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass
    return info


def find_twilight_window(title_keywords: tuple[str, ...] = ("twilight struggle", "twilightstruggle")) -> WindowRect | None:
    """Locate the Twilight Struggle desktop window on macOS or Windows."""
    sys_name = platform.system()
    if sys_name == "Darwin":
        try:
            import Quartz

            wins = Quartz.CGWindowListCopyWindowInfo(
                Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
                Quartz.kCGNullWindowID,
            )
            best: WindowRect | None = None
            best_area = 0
            for w in wins or []:
                owner = str(w.get("kCGWindowOwnerName", ""))
                name = str(w.get("kCGWindowName", ""))
                hay = f"{owner} {name}".lower()
                if any(k in hay for k in title_keywords):
                    b = w.get("kCGWindowBounds", {})
                    bw = int(round(float(b.get("Width", 0))))
                    bh = int(round(float(b.get("Height", 0))))
                    if bw >= 300 and bh >= 200 and bw * bh > best_area:
                        best_area = bw * bh
                        best = WindowRect(
                            x=int(round(float(b.get("X", 0)))),
                            y=int(round(float(b.get("Y", 0)))),
                            width=bw,
                            height=bh,
                            title=name or owner,
                            owner=owner,
                        )
            return best
        except Exception:
            return None

    if sys_name == "Windows":
        try:
            import ctypes.wintypes as wt

            user32 = ctypes.windll.user32
            found: list[WindowRect] = []

            @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
            def enum_cb(hwnd: int, _lparam: int) -> bool:
                if not user32.IsWindowVisible(hwnd):
                    return True
                length = user32.GetWindowTextLengthW(hwnd)
                if length <= 0:
                    return True
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                title = buf.value
                if any(k in title.lower() for k in title_keywords):
                    crect = wt.RECT()
                    if user32.GetClientRect(hwnd, ctypes.byref(crect)):
                        pt = wt.POINT(0, 0)
                        user32.ClientToScreen(hwnd, ctypes.byref(pt))
                        w_px = int(crect.right - crect.left)
                        h_px = int(crect.bottom - crect.top)
                        if w_px >= 300 and h_px >= 200:
                            found.append(
                                WindowRect(
                                    x=int(pt.x),
                                    y=int(pt.y),
                                    width=w_px,
                                    height=h_px,
                                    title=title,
                                    owner="TwilightStruggle.exe",
                                )
                            )
                return True

            user32.EnumWindows(enum_cb, 0)
            if found:
                return max(found, key=lambda r: r.width * r.height)
        except Exception:
            return None

    return None


def get_primary_monitor_rect() -> WindowRect:
    """Fallback rect covering the primary monitor."""
    import mss

    with mss.mss() as sct:
        mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        return WindowRect(
            x=int(mon["left"]),
            y=int(mon["top"]),
            width=int(mon["width"]),
            height=int(mon["height"]),
            title="Primary Monitor",
            owner="desktop",
        )


def capture_rect_bgr(rect: WindowRect) -> np.ndarray:
    """Capture a screen rectangle as a contiguous BGR uint8 image (H, W, 3)."""
    import mss

    region = {
        "left": int(rect.x),
        "top": int(rect.y),
        "width": int(rect.width),
        "height": int(rect.height),
    }
    with mss.mss() as sct:
        raw = sct.grab(region)
        bgra = np.asarray(raw, dtype=np.uint8)
        return np.ascontiguousarray(bgra[:, :, :3])


class SafeActuator:
    """Cross-platform local mouse/keyboard actuator with dry-run & fail-safe protection."""

    def __init__(self, dry_run: bool = True, click_delay: float = 0.25):
        self.dry_run = bool(dry_run)
        self.click_delay = float(click_delay)
        self.last_click_norm: tuple[float, float] | None = None
        self.last_click_label: str = ""
        try:
            import pyautogui

            pyautogui.FAILSAFE = True
            pyautogui.PAUSE = 0.04
        except Exception:
            pass

    def click_norm(
        self,
        rect: WindowRect,
        nx: float,
        ny: float,
        label: str = "",
        clicks: int = 1,
        move_duration: float = 0.14,
    ) -> dict[str, Any]:
        sx, sy = rect.norm_to_screen(nx, ny)
        self.last_click_norm = (float(nx), float(ny))
        self.last_click_label = label
        event = {
            "dry_run": self.dry_run,
            "label": label,
            "norm": [round(float(nx), 4), round(float(ny), 4)],
            "screen": [sx, sy],
            "clicks": clicks,
        }
        if not self.dry_run:
            import pyautogui

            pyautogui.moveTo(sx, sy, duration=move_duration)
            pyautogui.click(x=sx, y=sy, clicks=clicks, interval=0.08)
            if self.click_delay > 0:
                time.sleep(self.click_delay)
        return event

    def drag_norm(
        self,
        rect: WindowRect,
        src_nx: float,
        src_ny: float,
        dst_nx: float,
        dst_ny: float,
        label: str = "",
        duration: float = 0.28,
    ) -> dict[str, Any]:
        sx0, sy0 = rect.norm_to_screen(src_nx, src_ny)
        sx1, sy1 = rect.norm_to_screen(dst_nx, dst_ny)
        self.last_click_norm = (float(dst_nx), float(dst_ny))
        self.last_click_label = label
        event = {
            "dry_run": self.dry_run,
            "label": label,
            "from_norm": [round(float(src_nx), 4), round(float(src_ny), 4)],
            "to_norm": [round(float(dst_nx), 4), round(float(dst_ny), 4)],
            "from_screen": [sx0, sy0],
            "to_screen": [sx1, sy1],
        }
        if not self.dry_run:
            import pyautogui

            pyautogui.moveTo(sx0, sy0, duration=0.12)
            pyautogui.dragTo(sx1, sy1, duration=duration, button="left")
            if self.click_delay > 0:
                time.sleep(self.click_delay)
        return event
