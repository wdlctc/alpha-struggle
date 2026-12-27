#!/usr/bin/env python3
"""Lightweight H.264 MP4 window recorder for Steam Twilight Struggle matches.

Uses `mss` + `find_twilight_window()` to grab exact game window frames in a background
thread without touching `:8770` HTTP polling, piping BGR24 frames into `ffmpeg`
(`imageio-ffmpeg` or system `ffmpeg`) with `libx264 -pix_fmt yuv420p -movflags +faststart`.

Usage (standalone):
    python scripts/record_steam_match.py --out recordings/test.mp4 --fps 10 --duration 15
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_struggle.steam_bridge.window_io import capture_rect_bgr, find_twilight_window


def resolve_ffmpeg_exe() -> str | None:
    """Return path to `ffmpeg` executable (preferring system PATH, falling back to `imageio-ffmpeg`)."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return None


class SteamWindowRecorder:
    """Background thread recorder capturing the Twilight Struggle window to H.264 MP4."""

    def __init__(
        self,
        output_path: str | Path,
        fps: float = 10.0,
        crf: int = 23,
        preset: str = "veryfast",
        hud_url: str | None = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.fps = max(1.0, float(fps))
        self.crf = int(crf)
        self.preset = str(preset)
        self.hud_url = hud_url
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._cv_writer: cv2.VideoWriter | None = None
        self.frames_written: int = 0
        self.width: int = 0
        self.height: int = 0
        self.started_at: float = 0.0
        self.stopped_at: float = 0.0
        self.backend: str = ""
        self.error: str | None = None

    def _grab_frame(self) -> np.ndarray | None:
        rect = find_twilight_window()
        if rect is not None and rect.width >= 320 and rect.height >= 200:
            try:
                frame = capture_rect_bgr(rect)
                if frame is not None and frame.size > 0:
                    return frame
            except Exception:
                pass
        if self.hud_url:
            try:
                from scripts.play_vs_steam_ai import _capture_raw

                return _capture_raw(self.hud_url)
            except Exception:
                return None
        return None

    def _open_encoder(self, width: int, height: int) -> None:
        # H.264 yuv420p requires even dimensions
        self.width = width - (width % 2)
        self.height = height - (height % 2)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = resolve_ffmpeg_exe()
        if ffmpeg:
            cmd = [
                ffmpeg,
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
                f"{self.width}x{self.height}",
                "-r",
                f"{self.fps:.3f}",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                self.preset,
                "-crf",
                str(self.crf),
                "-g",
                str(max(30, int(round(self.fps * 10.0)))),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+frag_keyframe+empty_moov+default_base_moof",
                str(self.output_path),
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            self.backend = "ffmpeg-libx264"
            return

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._cv_writer = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, (self.width, self.height))
        self.backend = "opencv-mp4v"

    def _write_frame(self, frame: np.ndarray) -> None:
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        frame = np.ascontiguousarray(frame)
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(frame.tobytes())
            self.frames_written += 1
        elif self._cv_writer is not None:
            self._cv_writer.write(frame)
            self.frames_written += 1

    def _run(self) -> None:
        period = 1.0 / self.fps
        last_frame: np.ndarray | None = None
        next_t = time.perf_counter()
        try:
            while not self._stop_evt.is_set():
                now = time.perf_counter()
                if now < next_t:
                    self._stop_evt.wait(min(0.05, next_t - now))
                    continue
                next_t += period
                if now - next_t > period * 3:
                    next_t = now + period

                frame = self._grab_frame()
                if frame is not None:
                    last_frame = frame
                elif last_frame is not None:
                    frame = last_frame
                else:
                    continue

                if self.width == 0:
                    self._open_encoder(int(frame.shape[1]), int(frame.shape[0]))
                self._write_frame(frame)
        except Exception as exc:
            self.error = str(exc)
        finally:
            self._close_encoder()

    def _close_encoder(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.wait(timeout=15)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._cv_writer is not None:
            try:
                self._cv_writer.release()
            except Exception:
                pass
            self._cv_writer = None

    def start(self) -> "SteamWindowRecorder":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_evt.clear()
        self.started_at = time.time()
        self._thread = threading.Thread(target=self._run, name="SteamWindowRecorder", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=20.0)
            self._thread = None
        self.stopped_at = time.time()
        size_mb = round(self.output_path.stat().st_size / (1024 * 1024), 2) if self.output_path.exists() else 0.0
        return {
            "path": str(self.output_path),
            "backend": self.backend,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "frames": self.frames_written,
            "duration_s": round(max(0.0, self.stopped_at - self.started_at), 1),
            "size_mb": size_mb,
            "error": self.error,
        }

    def __enter__(self) -> "SteamWindowRecorder":
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.stop()


def main() -> None:
    p = argparse.ArgumentParser(description="Record Steam Twilight Struggle window to H.264 MP4")
    p.add_argument("--out", type=str, required=True, help="Output .mp4 path")
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--crf", type=int, default=23)
    p.add_argument("--duration", type=float, default=0.0, help="Seconds to record (0 = until Ctrl+C)")
    p.add_argument("--hud-url", type=str, default="http://127.0.0.1:8770")
    args = p.parse_args()

    rec = SteamWindowRecorder(args.out, fps=args.fps, crf=args.crf, hud_url=args.hud_url)
    print(f"[recorder] Recording Twilight Struggle -> {args.out} ({args.fps} fps)...", flush=True)
    rec.start()
    try:
        if args.duration > 0:
            time.sleep(args.duration)
        else:
            while True:
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        stats = rec.stop()
        print(f"[recorder] Saved video: {stats}", flush=True)


if __name__ == "__main__":
    main()
