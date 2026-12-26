"""Lightweight cross-platform (macOS + Windows) Twilight Struggle window MP4 recorder.

Captures the live Playdek Twilight Struggle window directly via `window_io.capture_rect_bgr`
in a low-overhead background thread (no mouse interference, no HUD HTTP lock contention) and
streams frames into `ffmpeg` (H.264 `.mp4`, `+faststart`) with automatic `cv2.VideoWriter`
fallback if `ffmpeg` is unavailable.
"""

from __future__ import annotations

import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from alpha_struggle.steam_bridge.window_io import WindowRect, capture_rect_bgr, find_twilight_window


def _even(n: int) -> int:
    return max(2, int(n) - (int(n) % 2))


def _fit_target_size(src_w: int, src_h: int, max_width: int = 1280) -> tuple[int, int]:
    if src_w <= max_width:
        return _even(src_w), _even(src_h)
    scale = float(max_width) / float(src_w)
    return _even(round(src_w * scale)), _even(round(src_h * scale))


class SteamGameRecorder:
    """Background window recorder that writes a compact H.264 MP4 for a single game."""

    def __init__(
        self,
        output_path: str | Path,
        fps: float = 5.0,
        max_width: int = 1280,
        log_fn: Any = print,
        hud_url: str | None = None,
        min_free_gb_for_native_sc: float = 25.0,
    ) -> None:
        self.output_path = Path(output_path)
        self.fps = max(1.0, min(30.0, float(fps)))
        self.max_width = max(320, int(max_width))
        self.log_fn = log_fn
        self.hud_url = hud_url.rstrip("/") if hud_url else None
        self.min_free_gb_for_native_sc = float(min_free_gb_for_native_sc)
        self._use_hud_stream = False
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._sc_proc: subprocess.Popen[bytes] | None = None
        self._frame_count = 0
        self._started_at = 0.0
        self._backend = "none"

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def _try_start_macos_screencapture(self) -> bool:
        """On macOS, prefer native `/usr/sbin/screencapture -v -R x,y,w,h` (VideoToolbox H.264).

        Avoids concurrent Quartz `CGWindowListCreateImage` calls from a background thread,
        which starve/deadlock macOS WindowServer alongside `:8770 /api/capture`.
        """
        if sys.platform != "darwin":
            return False
        if self.hud_url:
            try:
                free_gb = shutil.disk_usage(self.output_path.parent).free / float(1024**3)
            except Exception:
                free_gb = 999.0
            if free_gb < self.min_free_gb_for_native_sc:
                self._use_hud_stream = True
                self.log_fn(
                    f"[record] Free disk {free_gb:.1f} GiB < {self.min_free_gb_for_native_sc:.0f} GiB -> "
                    f"using compact HUD-stream H.264 MP4 ({self.fps:.1f} fps) instead of 15GB+ screencapture .mov"
                )
                return False
        sc_bin = "/usr/sbin/screencapture"
        if not Path(sc_bin).exists():
            return False
        win = find_twilight_window()
        if not isinstance(win, WindowRect) or win.width < 100 or win.height < 100:
            return False
        if self.output_path.suffix.lower() == ".mp4":
            self.output_path = self.output_path.with_suffix(".mov")
        if self.output_path.exists():
            try:
                self.output_path.unlink()
            except Exception:
                pass
        rect_arg = f"{int(win.x)},{int(win.y)},{int(win.width)},{int(win.height)}"
        cmd = [sc_bin, "-v", "-x", "-R", rect_arg, str(self.output_path)]
        try:
            self._sc_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._backend = "macos:screencapture"
            self.log_fn(
                f"[record] Started macOS native recording -> {self.output_path} "
                f"(region={rect_arg}, backend={self._backend})"
            )
            return True
        except Exception:
            self._sc_proc = None
            return False

    def start(self) -> None:
        if (self._thread is not None and self._thread.is_alive()) or (
            self._sc_proc is not None and self._sc_proc.poll() is None
        ):
            return
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._stop_evt.clear()
        self._frame_count = 0
        self._started_at = time.time()
        if self._try_start_macos_screencapture():
            return
        self._thread = threading.Thread(target=self._run, name="SteamGameRecorder", daemon=True)
        self._thread.start()
        self.log_fn(f"[record] Started recording -> {self.output_path} ({self.fps:.1f} fps)")

    def stop(self) -> Path | None:
        self._stop_evt.set()
        if self._sc_proc is not None:
            try:
                if self._sc_proc.poll() is None:
                    self._sc_proc.send_signal(signal.SIGINT)
                    self._sc_proc.wait(timeout=10.0)
            except Exception:
                try:
                    self._sc_proc.terminate()
                    self._sc_proc.wait(timeout=4.0)
                except Exception:
                    pass
            self._sc_proc = None
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None
        dur = max(0.0, time.time() - self._started_at) if self._started_at else 0.0
        if self.output_path.exists() and self.output_path.stat().st_size > 0:
            mb = self.output_path.stat().st_size / (1024 * 1024)
            frames_info = f"{self._frame_count} frames, " if self._backend != "macos:screencapture" else ""
            self.log_fn(
                f"[record] Saved video -> {self.output_path} "
                f"({frames_info}{dur:.1f}s, {mb:.2f} MB, backend={self._backend})"
            )
            return self.output_path
        self.log_fn(f"[record] Stopped recorder with no output video ({self._frame_count} frames).")
        return None

    @staticmethod
    def _working_ffmpeg() -> str | None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            try:
                import imageio_ffmpeg

                ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg_bin = None
        if not ffmpeg_bin:
            return None
        try:
            probe = subprocess.run(
                [ffmpeg_bin, "-version"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            )
            if probe.returncode == 0:
                return ffmpeg_bin
        except Exception:
            pass
        return None

    def _open_writer(self, out_w: int, out_h: int) -> tuple[str, Any]:
        ffmpeg_bin = self._working_ffmpeg()
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{out_w}x{out_h}",
                "-r",
                f"{self.fps:.3f}",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "24",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.output_path),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return "ffmpeg", proc

        for codec in ("avc1", "mp4v"):
            fourcc = cv2.VideoWriter_fourcc(*codec)
            vw = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, (out_w, out_h))
            if vw.isOpened():
                return f"cv2:{codec}", vw
            vw.release()
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, (out_w, out_h))
        return "cv2:mp4v", vw

    def _write_frame(self, backend: str, writer: Any, frame: np.ndarray, out_w: int, out_h: int) -> bool:
        if frame.shape[1] != out_w or frame.shape[0] != out_h:
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        if backend == "ffmpeg":
            if writer.stdin is None or writer.poll() is not None:
                return False
            try:
                writer.stdin.write(frame.tobytes())
                return True
            except BrokenPipeError:
                return False
        writer.write(frame)
        return True

    def _close_writer(self, backend: str, writer: Any) -> None:
        if writer is None:
            return
        if backend == "ffmpeg":
            try:
                if writer.stdin is not None:
                    writer.stdin.flush()
                    writer.stdin.close()
            except Exception:
                pass
            try:
                writer.wait(timeout=8.0)
            except Exception:
                try:
                    writer.terminate()
                except Exception:
                    pass
        else:
            try:
                writer.release()
            except Exception:
                pass

    def _grab_hud_frame(self) -> np.ndarray | None:
        if not self.hud_url:
            return None
        try:
            with urllib.request.urlopen(f"{self.hud_url}/api/frame.jpg", timeout=1.5) as resp:
                raw = resp.read()
            if not raw:
                return None
            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            return frame if (frame is not None and frame.size > 0) else None
        except Exception:
            return None

    def _run(self) -> None:
        period = 1.0 / self.fps
        backend = "none"
        writer: Any = None
        out_w, out_h = 0, 0
        win = None
        last_win_refresh = 0.0
        try:
            while not self._stop_evt.is_set():
                t0 = time.monotonic()
                frame: np.ndarray | None = None
                if self._use_hud_stream:
                    frame = self._grab_hud_frame()
                else:
                    if win is None or (t0 - last_win_refresh) >= 5.0:
                        win = find_twilight_window()
                        last_win_refresh = t0
                    if win is not None:
                        try:
                            frame = capture_rect_bgr(win)
                        except Exception:
                            frame = None
                            win = None
                if frame is not None and frame.size > 0:
                    if writer is None:
                        out_w, out_h = _fit_target_size(frame.shape[1], frame.shape[0], self.max_width)
                        backend, writer = self._open_writer(out_w, out_h)
                        self._backend = f"hud+{backend}" if self._use_hud_stream else backend
                    if self._write_frame(backend, writer, frame, out_w, out_h):
                        self._frame_count += 1
                elapsed = time.monotonic() - t0
                rem = period - elapsed
                if rem > 0:
                    self._stop_evt.wait(rem)
        finally:
            self._close_writer(backend, writer)
