"""Portable loader for the compiled DeepStruggle C++20 `ts_engine` extension and baseline bots."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import ModuleType

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEEPSTRUGGLE_ROOT = PROJECT_ROOT / "external" / "DeepStruggle"


def _candidate_build_dirs() -> list[Path]:
    env_dir = os.environ.get("TS_ENGINE_BUILD_DIR")
    dirs: list[Path] = []
    if env_dir:
        dirs.append(Path(env_dir))
    dirs.extend(
        [
            DEEPSTRUGGLE_ROOT / "build" / "release",
            DEEPSTRUGGLE_ROOT / "build",
            PROJECT_ROOT / "build" / "release",
            PROJECT_ROOT / "build",
        ]
    )
    return dirs


def ensure_deepstruggle_on_path() -> Path:
    """Add DeepStruggle build output and Python root to `sys.path` if not already present."""
    for d in _candidate_build_dirs():
        if d.exists():
            ds = str(d)
            if ds not in sys.path:
                sys.path.insert(0, ds)
    ds_root = str(DEEPSTRUGGLE_ROOT)
    if DEEPSTRUGGLE_ROOT.exists() and ds_root not in sys.path:
        sys.path.append(ds_root)
    return DEEPSTRUGGLE_ROOT


def load_ts_engine() -> ModuleType:
    """Import and return the compiled `ts_engine` nanobind module."""
    ensure_deepstruggle_on_path()
    try:
        import ts_engine  # type: ignore[import-not-found]
    except ImportError as exc:
        searched = ", ".join(str(p) for p in _candidate_build_dirs())
        raise ImportError(
            "Could not import compiled `ts_engine` C++20 extension.\n"
            f"Searched: {searched}\n"
            "Build it first with: bash scripts/build_engine.sh"
        ) from exc
    return ts_engine
