"""Cross-platform window discovery, screen capture, and safe GUI actuation (macOS & Windows).

Designed strictly for local offline Steam Pass & Play (hotseat) mode:
- Never modifies or injects into game binaries.
- Never bypasses OS permissions; clearly reports missing macOS Accessibility / Screen Recording grants.
- Uses normalized window coordinates (0..1) so profiles transfer across window sizes & DPI scales.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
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
    hwnd: int = 0
    pid: int = 0
    title_bar_height: int = 0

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


def _macos_title_bar_height() -> int:
    """Return standard macOS Cocoa titled-window title bar height in logical points (typically 28pt)."""
    try:
        import AppKit

        f = AppKit.NSWindow.frameRectForContentRect_styleMask_(
            ((0.0, 0.0), (1024.0, 640.0)),
            AppKit.NSWindowStyleMaskTitled,
        )
        tb = int(round(float(f.size.height) - 640.0))
        if 16 <= tb <= 48:
            return tb
    except Exception:
        pass
    return 28


def _macos_is_fullscreen_bounds(bx: int, by: int, bw: int, bh: int) -> bool:
    """Check whether a macOS window frame matches a full display (borderless/fullscreen, no title bar)."""
    try:
        import AppKit

        for scr in AppKit.NSScreen.screens():
            sf = scr.frame()
            sw = int(round(float(sf.size.width)))
            sh = int(round(float(sf.size.height)))
            if abs(bw - sw) <= 2 and abs(bh - sh) <= 2:
                return True
    except Exception:
        pass
    return by == 0 and bw >= 1280 and bh >= 800


_NON_GAME_OWNER_TOKENS: tuple[str, ...] = (
    "antigravity",
    "cursor",
    "code",
    "electron",
    "chrome",
    "chromium",
    "safari",
    "firefox",
    "arc",
    "brave",
    "edge",
    "terminal",
    "iterm",
    "warp",
    "alacritty",
    "kitty",
    "steam",
    "finder",
    "lark",
    "feishu",
    "slack",
    "discord",
    "wechat",
    "notes",
    "preview",
    "python",
)


def is_twilight_game_owner(owner: str) -> bool:
    """Return True ONLY when `owner` belongs to the actual Twilight Struggle game process.

    Prevents matching IDEs, browsers, terminals, or chat windows (e.g. Antigravity titled
    'Twilight Struggle RL Training') whose window title happens to mention 'Twilight Struggle'.
    """
    owner_flat = re.sub(r"[^a-z0-9]", "", str(owner or "").lower())
    if not owner_flat:
        return False
    if any(bad in owner_flat for bad in _NON_GAME_OWNER_TOKENS):
        return False
    return ("twilightstruggle" in owner_flat) or ("twilight" in owner_flat) or ("playdek" in owner_flat)


def find_twilight_window(title_keywords: tuple[str, ...] = ("twilight struggle", "twilightstruggle")) -> WindowRect | None:
    """Locate the Twilight Struggle desktop window on macOS or Windows."""
    sys_name = platform.system()
    if sys_name == "Darwin":
        try:
            import Quartz

            scale = 1.0
            try:
                import AppKit

                main_scr = AppKit.NSScreen.mainScreen()
                if main_scr is not None:
                    scale = float(main_scr.backingScaleFactor())
            except Exception:
                scale = 1.0

            tb_default = _macos_title_bar_height()
            best: WindowRect | None = None
            best_area = 0
            for list_opt in (
                Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
                Quartz.kCGWindowListOptionAll | Quartz.kCGWindowListExcludeDesktopElements,
            ):
                wins = Quartz.CGWindowListCopyWindowInfo(list_opt, Quartz.kCGNullWindowID)
                for w in wins or []:
                    layer = int(w.get("kCGWindowLayer", 0))
                    if layer != 0:
                        continue
                    owner = str(w.get("kCGWindowOwnerName", ""))
                    name = str(w.get("kCGWindowName", ""))
                    if not is_twilight_game_owner(owner):
                        continue
                    hay = f"{owner} {name}".lower()
                    if any(k in hay for k in title_keywords):
                        b = w.get("kCGWindowBounds", {})
                        bx = int(round(float(b.get("X", 0))))
                        by = int(round(float(b.get("Y", 0))))
                        bw = int(round(float(b.get("Width", 0))))
                        bh = int(round(float(b.get("Height", 0))))
                        if bw >= 300 and bh >= 200 and bw * bh > best_area:
                            best_area = bw * bh
                            tb_h = 0 if _macos_is_fullscreen_bounds(bx, by, bw, bh) else tb_default
                            client_y = by + tb_h
                            client_h = max(200, bh - tb_h)
                            best = WindowRect(
                                x=bx,
                                y=client_y,
                                width=bw,
                                height=client_h,
                                title=name or owner,
                                owner=owner,
                                scale=scale,
                                hwnd=int(w.get("kCGWindowNumber", 0)),
                                pid=int(w.get("kCGWindowOwnerPID", 0)),
                                title_bar_height=tb_h,
                            )
                if best is not None:
                    break
            return best
        except Exception:
            return None

    if sys_name == "Windows":
        try:
            import ctypes.wintypes as wt

            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            found_exact_exe: list[WindowRect] = []
            found_fallback: list[WindowRect] = []

            def _get_window_exe(hwnd: int) -> tuple[int, str]:
                pid = wt.DWORD(0)
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                pid_int = int(pid.value)
                if pid_int <= 0:
                    return 0, ""
                hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid_int)
                if not hproc:
                    return pid_int, ""
                try:
                    pbuf = ctypes.create_unicode_buffer(1024)
                    plen = wt.DWORD(len(pbuf))
                    if kernel32.QueryFullProcessImageNameW(hproc, 0, pbuf, ctypes.byref(plen)):
                        return pid_int, Path(pbuf.value).name
                    return pid_int, ""
                finally:
                    kernel32.CloseHandle(hproc)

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
                    pid_int, exe_name = _get_window_exe(hwnd)
                    exe_low = exe_name.lower()
                    # Reject non-game windows (e.g. maximized browser/Antigravity/IDE tabs titled
                    # "Twilight Struggle ...") that previously beat the 1600x900 TwilightStruggle.exe
                    # window via `max(area)`!
                    if exe_low and exe_low != "twilightstruggle.exe":
                        return True
                    crect = wt.RECT()
                    if user32.GetClientRect(hwnd, ctypes.byref(crect)):
                        pt = wt.POINT(0, 0)
                        user32.ClientToScreen(hwnd, ctypes.byref(pt))
                        w_px = int(crect.right - crect.left)
                        h_px = int(crect.bottom - crect.top)
                        if w_px >= 300 and h_px >= 200:
                            wr = WindowRect(
                                x=int(pt.x),
                                y=int(pt.y),
                                width=w_px,
                                height=h_px,
                                title=title,
                                owner=exe_name or "TwilightStruggle.exe",
                                hwnd=int(hwnd),
                                pid=pid_int,
                            )
                            if exe_low == "twilightstruggle.exe":
                                found_exact_exe.append(wr)
                            elif title.strip().lower() in ("twilightstruggle", "twilight struggle"):
                                found_fallback.append(wr)
                return True

            user32.EnumWindows(enum_cb, 0)
            candidates = found_exact_exe or found_fallback
            if candidates:
                return max(candidates, key=lambda r: r.width * r.height)
        except Exception:
            return None

    return None


def launch_twilight_struggle(
    timeout_s: float = 75.0,
    app_id: int = 406290,
    log_fn: Any = print,
    retry_interval_s: float = 20.0,
) -> WindowRect | None:
    """Launch Steam Twilight Struggle (AppID 406290) from scratch if not already open and wait for its window.

    Re-triggers the Steam URI every `retry_interval_s` seconds so a launch fired right after a Playdek
    crash (while Steam is still finishing cloud sync / cleanup) is never silently dropped.

    Cross-platform:
      - macOS:   `open steam://rungameid/406290`
      - Windows: `os.startfile('steam://rungameid/406290')`
      - Linux:   `xdg-open steam://rungameid/406290`
    """
    existing = find_twilight_window()
    if existing is not None:
        focus_window(existing)
        return existing

    steam_uri = f"steam://rungameid/{int(app_id)}"
    sys_name = platform.system()

    def _trigger_steam_uri(attempt_idx: int) -> None:
        if attempt_idx == 0:
            log_fn(f"[launch] Twilight Struggle not running -> starting via Steam ({steam_uri})...")
        else:
            log_fn(f"[launch] Window not visible yet -> retrying Steam launch ({steam_uri}, attempt {attempt_idx + 1})...")
        if sys_name == "Darwin":
            subprocess.Popen(["open", steam_uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif sys_name == "Windows":
            try:
                os.startfile(steam_uri)  # type: ignore[attr-defined]
            except Exception:
                subprocess.Popen(["cmd", "/c", "start", "", steam_uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(["xdg-open", steam_uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    attempt = 0
    _trigger_steam_uri(attempt)
    now = time.time()
    deadline = now + float(timeout_s)
    next_retry = now + max(5.0, float(retry_interval_s))
    while time.time() < deadline:
        win = find_twilight_window()
        if win is not None:
            log_fn(f"[launch] Twilight Struggle window detected ({win.width}x{win.height}, pid={win.pid})")
            focus_window(win)
            return win
        if time.time() >= next_retry and (deadline - time.time()) >= 5.0:
            attempt += 1
            _trigger_steam_uri(attempt)
            next_retry = time.time() + max(5.0, float(retry_interval_s))
        time.sleep(1.0)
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


def _macos_frontmost_state() -> tuple[int | None, str | None]:
    """Return `(front_layer0_pid, blocking_system_dialog_owner)` directly from macOS WindowServer (no AppKit runloop cache!)."""
    import Quartz

    wins = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID,
    )
    front_pid: int | None = None
    for w in wins or []:
        owner = str(w.get("kCGWindowOwnerName") or "")
        bounds = w.get("kCGWindowBounds") or {}
        bw = float(bounds.get("Width", 0.0))
        bh = float(bounds.get("Height", 0.0))
        if owner in ("UserNotificationCenter", "SecurityAgent", "CoreServicesUIAgent", "loginwindow") and bw >= 120 and bh >= 60:
            return front_pid, owner
        if front_pid is None and int(w.get("kCGWindowLayer", 0)) == 0 and bw >= 100 and bh >= 80:
            try:
                front_pid = int(w.get("kCGWindowOwnerPID"))
            except Exception:
                pass
    return front_pid, None


_SLEEP_GUARD_REGISTERED = False


def is_windows_desktop_locked() -> bool:
    """Return True on Windows when the interactive desktop is locked (screensaver / lock screen)."""
    if platform.system() != "Windows":
        return False
    try:
        user32 = ctypes.windll.user32
        hdesk = user32.OpenInputDesktop(0, False, 0x0100)
        if not hdesk:
            return True
        user32.CloseDesktop(hdesk)
        return False
    except Exception:
        return False


def prevent_windows_sleep(enable: bool = True) -> bool:
    """Use the documented Win32 SetThreadExecutionState API to keep display & system awake
    during long automated Steam sessions so idle screen-lock does not interrupt unattended games."""
    global _SLEEP_GUARD_REGISTERED
    if platform.system() != "Windows":
        return False
    try:
        kernel32 = ctypes.windll.kernel32
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        ES_DISPLAY_REQUIRED = 0x00000002
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED) if enable else ES_CONTINUOUS
        res = kernel32.SetThreadExecutionState(flags)
        if enable and not _SLEEP_GUARD_REGISTERED:
            _SLEEP_GUARD_REGISTERED = True
            atexit.register(prevent_windows_sleep, False)
        return bool(res)
    except Exception:
        return False


def select_default_layout_profile(root: Path, window_rect: WindowRect | None = None) -> Path:
    """Choose the best calibrated `configs/steam_layout_*.json` for the host OS & window aspect ratio.

    On Windows: uses `steam_layout_win_16_9.json` for widescreen 16:9 windows (`aspect >= 1.65`, e.g.
    1600x900 / 1920x1080) and `steam_layout_win.json` for classic 4:3 windows (e.g. 1024x768).
    """
    sys_name = platform.system()
    if sys_name == "Darwin":
        return root / "configs" / "steam_layout_mac.json"
    if sys_name == "Windows":
        p_16_9 = root / "configs" / "steam_layout_win_16_9.json"
        p_4_3 = root / "configs" / "steam_layout_win.json"
        if p_16_9.exists():
            rect = window_rect if window_rect is not None else find_twilight_window()
            if rect is not None and rect.height > 0:
                if (rect.width / float(rect.height)) >= 1.65:
                    return p_16_9
                return p_4_3 if p_4_3.exists() else p_16_9
            # No visible game window yet: check primary monitor aspect ratio
            try:
                mon = get_primary_monitor_rect()
                if mon.height > 0 and (mon.width / float(mon.height)) >= 1.65:
                    return p_16_9
            except Exception:
                pass
        return p_4_3
    return root / "configs" / "steam_layout_linux.json"


def focus_window(rect: WindowRect) -> bool:
    """Bring the target window to the foreground on macOS or Windows so clicks & fallback captures hit the game."""
    sys_name = platform.system()
    if sys_name == "Darwin":
        if not rect.pid:
            return False
        try:
            front_pid, blocker = _macos_frontmost_state()
            if blocker is not None:
                return False
            if front_pid == int(rect.pid):
                return True
            import AppKit

            app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(int(rect.pid))
            if app is None:
                return False
            ok = bool(app.activateWithOptions_(AppKit.NSApplicationActivateIgnoringOtherApps))
            if not ok:
                return False
            time.sleep(0.08)
            front_after, blocker_after = _macos_frontmost_state()
            return blocker_after is None and front_after == int(rect.pid)
        except Exception:
            return False

    if sys_name != "Windows" or not rect.hwnd:
        return False
    try:
        if is_windows_desktop_locked():
            return False
        prevent_windows_sleep(True)
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        hwnd = int(rect.hwnd)
        if not user32.IsWindow(hwnd):
            return False
        if user32.GetForegroundWindow() == hwnd and not user32.IsIconic(hwnd):
            return True
        SW_RESTORE = 9
        SW_SHOW = 5
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)
        else:
            user32.ShowWindow(hwnd, SW_SHOW)
        for attempt in range(2):
            fg = user32.GetForegroundWindow()
            fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
            cur_tid = kernel32.GetCurrentThreadId()
            attached = False
            if fg_tid and fg_tid != cur_tid:
                attached = bool(user32.AttachThreadInput(fg_tid, cur_tid, True))
            try:
                user32.BringWindowToTop(hwnd)
                # Sending a harmless Alt press/release allows SetForegroundWindow from a background helper
                user32.keybd_event(0x12, 0, 0, 0)
                user32.keybd_event(0x12, 0, 2, 0)
                ok = bool(user32.SetForegroundWindow(hwnd))
            finally:
                if attached:
                    user32.AttachThreadInput(fg_tid, cur_tid, False)
            time.sleep(0.06)
            if ok or user32.GetForegroundWindow() == hwnd:
                return True
            if attempt == 0:
                time.sleep(0.10)
        return user32.GetForegroundWindow() == hwnd
    except Exception:
        return False


def _cgimage_to_bgr(cg_img: Any, crop_top_frac: float = 0.0) -> np.ndarray | None:
    """Convert a macOS Quartz CGImageRef into a contiguous BGR uint8 ndarray, optionally cropping top title bar."""
    try:
        import Quartz

        img_w = int(Quartz.CGImageGetWidth(cg_img))
        img_h = int(Quartz.CGImageGetHeight(cg_img))
        bpr = int(Quartz.CGImageGetBytesPerRow(cg_img))
        bpp = int(Quartz.CGImageGetBitsPerPixel(cg_img))
        if img_w <= 0 or img_h <= 0 or bpp < 24:
            return None
        provider = Quartz.CGImageGetDataProvider(cg_img)
        if provider is None:
            return None
        cf_data = Quartz.CGDataProviderCopyData(provider)
        if cf_data is None:
            return None
        raw = bytes(cf_data)
        ch = bpp // 8
        arr = np.frombuffer(raw, dtype=np.uint8)
        if arr.size < img_h * bpr:
            return None
        arr = arr[: img_h * bpr].reshape((img_h, bpr))
        pixels = arr[:, : img_w * ch].reshape((img_h, img_w, ch))
        binfo = int(Quartz.CGImageGetBitmapInfo(cg_img))
        byte_order = binfo & int(Quartz.kCGBitmapByteOrderMask)
        alpha_info = binfo & int(Quartz.kCGBitmapAlphaInfoMask)
        if byte_order == int(Quartz.kCGBitmapByteOrder32Little) and alpha_info in (
            int(Quartz.kCGImageAlphaPremultipliedFirst),
            int(Quartz.kCGImageAlphaFirst),
            int(Quartz.kCGImageAlphaNoneSkipFirst),
        ):
            bgr = pixels[:, :, :3]
        elif byte_order in (0, int(Quartz.kCGBitmapByteOrder32Big)) and alpha_info in (
            int(Quartz.kCGImageAlphaPremultipliedLast),
            int(Quartz.kCGImageAlphaLast),
            int(Quartz.kCGImageAlphaNoneSkipLast),
        ):
            bgr = pixels[:, :, 2::-1]
        else:
            bgr = pixels[:, :, :3]
        if crop_top_frac > 0.0:
            dy = max(0, min(img_h - 1, int(round(img_h * crop_top_frac))))
            bgr = bgr[dy:, :, :]
        if bgr.size == 0 or float(bgr.mean()) < 2.0:
            return None
        return np.ascontiguousarray(bgr)
    except Exception:
        return None


def _capture_macos_cgwindow(rect: WindowRect) -> np.ndarray | None:
    """Capture a macOS window's client area directly via CGWindowListCreateImage at native BestResolution (e.g. 2048x1280 on 2x Retina)."""
    if platform.system() != "Darwin" or not rect.hwnd:
        return None
    try:
        import Quartz

        opts = Quartz.kCGWindowImageBoundsIgnoreFraming | Quartz.kCGWindowImageBestResolution
        cg_img = Quartz.CGWindowListCreateImage(
            Quartz.CGRectNull,
            Quartz.kCGWindowListOptionIncludingWindow,
            int(rect.hwnd),
            opts,
        )
        if cg_img is None:
            return None
        total_h = float(rect.height + max(0, rect.title_bar_height))
        crop_frac = (float(rect.title_bar_height) / total_h) if (rect.title_bar_height > 0 and total_h > 0) else 0.0
        bgr = _cgimage_to_bgr(cg_img, crop_top_frac=crop_frac)
        if bgr is None:
            return None
        # Preserve native Retina pixels (2x = 2048x1280 on 1024x640 logical window -> 4x sharper OCR!),
        # only snapping minor 1-2px rounding drift to exact integer scale multiples of (rect.width, rect.height).
        if rect.width > 0 and rect.height > 0:
            scale_mult = max(1, int(round(float(bgr.shape[1]) / float(rect.width))))
            tgt_w = int(rect.width * scale_mult)
            tgt_h = int(rect.height * scale_mult)
            if bgr.shape[1] != tgt_w or bgr.shape[0] != tgt_h:
                import cv2

                bgr = cv2.resize(bgr, (tgt_w, tgt_h), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(bgr)
    except Exception:
        return None


def _capture_windows_printwindow(rect: WindowRect) -> np.ndarray | None:
    """Capture a Windows client area directly via PrintWindow(PW_RENDERFULLCONTENT), even when occluded."""
    if platform.system() != "Windows" or not rect.hwnd:
        return None
    try:
        import ctypes.wintypes as wt

        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        hwnd = int(rect.hwnd)

        wrect = wt.RECT()
        crect = wt.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(wrect)):
            return None
        if not user32.GetClientRect(hwnd, ctypes.byref(crect)):
            return None
        pt = wt.POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(pt))

        win_w = int(wrect.right - wrect.left)
        win_h = int(wrect.bottom - wrect.top)
        cli_w = int(crect.right - crect.left)
        cli_h = int(crect.bottom - crect.top)
        if win_w <= 0 or win_h <= 0 or cli_w <= 0 or cli_h <= 0:
            return None

        hwnd_dc = user32.GetWindowDC(hwnd)
        if not hwnd_dc:
            return None
        mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
        bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, win_w, win_h)
        old_bmp = gdi32.SelectObject(mem_dc, bmp)
        try:
            PW_RENDERFULLCONTENT = 2
            res = user32.PrintWindow(hwnd, mem_dc, PW_RENDERFULLCONTENT)
            if not res:
                return None

            class BITMAPINFOHEADER(ctypes.Structure):
                _fields_ = [
                    ("biSize", wt.DWORD),
                    ("biWidth", wt.LONG),
                    ("biHeight", wt.LONG),
                    ("biPlanes", wt.WORD),
                    ("biBitCount", wt.WORD),
                    ("biCompression", wt.DWORD),
                    ("biSizeImage", wt.DWORD),
                    ("biXPelsPerMeter", wt.LONG),
                    ("biYPelsPerMeter", wt.LONG),
                    ("biClrUsed", wt.DWORD),
                    ("biClrImportant", wt.DWORD),
                ]

            bmi = BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            bmi.biWidth = win_w
            bmi.biHeight = -win_h  # top-down DIB
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = 0  # BI_RGB

            buf = (ctypes.c_ubyte * (win_w * win_h * 4))()
            lines = gdi32.GetDIBits(mem_dc, bmp, 0, win_h, buf, ctypes.byref(bmi), 0)
            if lines != win_h:
                return None

            arr = np.frombuffer(buf, dtype=np.uint8).reshape((win_h, win_w, 4))
            dx = max(0, int(pt.x - wrect.left))
            dy = max(0, int(pt.y - wrect.top))
            cropped = arr[dy : dy + cli_h, dx : dx + cli_w, :3]
            if cropped.size == 0 or float(cropped.mean()) < 2.0:
                return None
            return np.ascontiguousarray(cropped)
        finally:
            gdi32.SelectObject(mem_dc, old_bmp)
            gdi32.DeleteObject(bmp)
            gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(hwnd, hwnd_dc)
    except Exception:
        return None


def capture_rect_bgr(rect: WindowRect) -> np.ndarray:
    """Capture a screen rectangle as a contiguous BGR uint8 image (H, W, 3).

    On Windows, prefers PrintWindow(PW_RENDERFULLCONTENT) so occluded Twilight Struggle windows
    are captured cleanly without showing the browser HUD on top. On macOS, prefers
    CGWindowListCreateImage (unoccluded, 1x nominal resolution, title bar cropped). Falls back
    to bringing the window forward and capturing via mss if needed.
    """
    sys_name = platform.system()
    if sys_name == "Windows" and rect.hwnd:
        pw = _capture_windows_printwindow(rect)
        if pw is not None:
            return pw
        focus_window(rect)
    elif sys_name == "Darwin" and rect.hwnd:
        cg = _capture_macos_cgwindow(rect)
        if cg is not None:
            return cg
        # Window handle may have gone stale (closed or recreated); re-verify before fallback
        fresh = find_twilight_window()
        if fresh is None:
            raise RuntimeError("Twilight Struggle window is no longer open")
        rect.x, rect.y, rect.width, rect.height = fresh.x, fresh.y, fresh.width, fresh.height
        rect.hwnd, rect.pid, rect.title_bar_height = fresh.hwnd, fresh.pid, fresh.title_bar_height
        cg2 = _capture_macos_cgwindow(rect)
        if cg2 is not None:
            return cg2
        if not focus_window(rect):
            raise RuntimeError("Could not focus Twilight Struggle window for capture")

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
        bgr = np.ascontiguousarray(bgra[:, :, :3])
        if sys_name == "Darwin" and rect.width > 0 and rect.height > 0:
            if bgr.shape[1] != rect.width or bgr.shape[0] != rect.height:
                import cv2

                bgr = cv2.resize(bgr, (int(rect.width), int(rect.height)), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(bgr)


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
        move_duration: float = 0.03,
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
            if rect.owner and not is_twilight_game_owner(rect.owner):
                raise RuntimeError(f"Refused to click non-game window owner={rect.owner!r} title={rect.title!r}")
            import pyautogui

            if (platform.system() == "Darwin" and rect.pid) or (platform.system() == "Windows" and rect.hwnd):
                if not focus_window(rect):
                    event["aborted"] = "desktop_locked" if is_windows_desktop_locked() else "target_window_not_focused"
                    return event
            pyautogui.moveTo(sx, sy, duration=move_duration)
            if platform.system() == "Darwin":
                # Unity/Playdek on macOS can drop 0ms click events within a single 60fps frame;
                # holding mouseDown ~50ms guarantees reliable single-click registration on UI buttons & cards.
                for ci in range(max(1, clicks)):
                    pyautogui.mouseDown(x=sx, y=sy, button="left")
                    time.sleep(0.05)
                    pyautogui.mouseUp(x=sx, y=sy, button="left")
                    if ci + 1 < clicks:
                        time.sleep(0.08)
            else:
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
            if rect.owner and not is_twilight_game_owner(rect.owner):
                raise RuntimeError(f"Refused to drag non-game window owner={rect.owner!r} title={rect.title!r}")
            import pyautogui

            if (platform.system() == "Darwin" and rect.pid) or (platform.system() == "Windows" and rect.hwnd):
                if not focus_window(rect):
                    event["aborted"] = "desktop_locked" if is_windows_desktop_locked() else "target_window_not_focused"
                    return event
            pyautogui.moveTo(sx0, sy0, duration=0.10)
            if platform.system() in ("Darwin", "Windows"):
                # Unity/Playdek needs a brief mouseDown hold (~80ms) before dragging so
                # IBeginDragHandler latches onto cards (Quagmire/Bear Trap) and ScrollRects, plus a
                # brief hover before mouseUp so IDropHandler registers the drop target cleanly.
                pyautogui.mouseDown(x=sx0, y=sy0, button="left", _pause=False)
                time.sleep(0.08)
                pyautogui.dragTo(sx1, sy1, duration=duration, button="left", mouseDownUp=False)
                time.sleep(0.08)
                pyautogui.mouseUp(x=sx1, y=sy1, button="left", _pause=False)
            else:
                pyautogui.dragTo(sx1, sy1, duration=duration, button="left")
            if self.click_delay > 0:
                time.sleep(self.click_delay)
        return event
