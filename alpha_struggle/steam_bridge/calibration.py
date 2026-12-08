"""Resolution-independent Steam layout profile & 4-point affine map calibration for 84 countries."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from alpha_struggle.engine_loader import DEEPSTRUGGLE_ROOT

# 4 geographically extreme anchor countries for rapid affine calibration on Playdek's map
DEFAULT_ANCHOR_COUNTRY_IDS = [
    0,   # Canada (top-left)
    45,  # Japan (top-right / far east)
    82,  # Argentina (bottom-left)
    41,  # Australia (bottom-right)
]


def _load_canonical_map_coords() -> dict[int, tuple[float, float, str]]:
    with (DEEPSTRUGGLE_ROOT / "rules" / "map.json").open("r", encoding="utf-8") as f:
        m = json.load(f)
    out: dict[int, tuple[float, float, str]] = {}
    for c in m["countries"]:
        pos = c.get("pos", [500, 300])
        out[int(c["id"])] = (float(pos[0]), float(pos[1]), str(c["name"]))
    return out


CANONICAL_MAP_COORDS = _load_canonical_map_coords()


def _default_country_points() -> dict[str, list[float]]:
    """Initial normalized [nx, ny] guess mapped to Playdek's standard 16:9 board area."""
    pts: dict[str, list[float]] = {}
    xs = [v[0] for v in CANONICAL_MAP_COORDS.values()]
    ys = [v[1] for v in CANONICAL_MAP_COORDS.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    # Playdek's map occupies roughly x in [0.06, 0.94], y in [0.13, 0.77]
    for cid, (cx, cy, _name) in CANONICAL_MAP_COORDS.items():
        nx = 0.06 + ((cx - min_x) / span_x) * 0.88
        ny = 0.13 + ((cy - min_y) / span_y) * 0.64
        pts[str(cid)] = [round(nx, 4), round(ny, 4)]
    return pts


def fit_affine_map_points(
    anchor_observations: dict[int, tuple[float, float]],
) -> dict[str, list[float]]:
    """Fit a least-squares 2D affine transform from canonical map.json coords to Playdek normalized coords.

    Requires at least 3 non-collinear anchor countries (recommended: 4 corners — Canada, Japan,
    Argentina, Australia). Returns normalized [nx, ny] positions for all 84 countries.
    """
    if len(anchor_observations) < 3:
        raise ValueError("At least 3 anchor countries are required to fit an affine projection.")

    src = []
    dst = []
    for cid, (nx, ny) in anchor_observations.items():
        if int(cid) not in CANONICAL_MAP_COORDS:
            raise ValueError(f"Unknown country id: {cid}")
        cx, cy, _ = CANONICAL_MAP_COORDS[int(cid)]
        src.append([cx, cy, 1.0])
        dst.append([float(nx), float(ny)])

    A = np.asarray(src, dtype=np.float64)  # (K, 3)
    B = np.asarray(dst, dtype=np.float64)  # (K, 2)
    # Solve A @ M = B in least squares -> M is (3, 2)
    M, _, _, _ = np.linalg.lstsq(A, B, rcond=None)

    projected: dict[str, list[float]] = {}
    for cid, (cx, cy, _name) in CANONICAL_MAP_COORDS.items():
        if cid in anchor_observations:
            # Pin clicked anchors exactly
            ax, ay = anchor_observations[cid]
            projected[str(cid)] = [round(float(np.clip(ax, 0.0, 1.0)), 4), round(float(np.clip(ay, 0.0, 1.0)), 4)]
        else:
            p = np.array([cx, cy, 1.0], dtype=np.float64) @ M
            projected[str(cid)] = [
                round(float(np.clip(p[0], 0.01, 0.99)), 4),
                round(float(np.clip(p[1], 0.01, 0.99)), 4),
            ]
    return projected


@dataclass
class SteamLayoutProfile:
    """Resolution-independent normalized UI layout for Playdek's Steam Twilight Struggle client."""

    name: str = "default_16_9"
    # ROIs as [x0, y0, x1, y1] in normalized window coords
    rois: dict[str, list[float]] = field(
        default_factory=lambda: {
            "hand_tray": [0.05, 0.74, 0.95, 0.99],
            "handoff_banner": [0.22, 0.28, 0.78, 0.72],
            "dialog": [0.18, 0.20, 0.82, 0.82],
            "die_log": [0.00, 0.10, 0.99, 0.78],
            "hud_top": [0.00, 0.00, 1.00, 0.13],
        }
    )
    # Fallback static normalized click coordinates when OCR button matching isn't triggered
    buttons: dict[str, list[float]] = field(
        default_factory=lambda: {
            "handoff_continue": [0.50, 0.58],
            "confirm_done": [0.88, 0.86],
            "play_mode_event": [0.36, 0.56],
            "play_mode_ops_influence": [0.50, 0.56],
            "play_mode_ops_coup": [0.50, 0.56],
            "play_mode_ops_realign": [0.50, 0.56],
            "play_mode_space": [0.64, 0.56],
            "play_mode_event_first": [0.42, 0.56],
            "play_mode_ops_first": [0.58, 0.56],
            "play_mode_discard": [0.50, 0.56],
            "op_mode_influence": [0.38, 0.56],
            "op_mode_coup": [0.50, 0.56],
            "op_mode_realign": [0.62, 0.56],
            "roll_die": [0.50, 0.60],
            "branch_0": [0.42, 0.58],
            "branch_1": [0.58, 0.58],
        }
    )
    # All 84 countries: str(country_id) -> [nx, ny]
    countries: dict[str, list[float]] = field(default_factory=_default_country_points)
    calibrated_anchors: dict[str, list[float]] = field(default_factory=dict)

    def get_country_xy(self, country_id: int) -> tuple[float, float]:
        pt = self.countries.get(str(int(country_id)))
        if pt is None:
            raise KeyError(f"Country {country_id} not in layout profile")
        return float(pt[0]), float(pt[1])

    def set_country_xy(self, country_id: int, nx: float, ny: float) -> None:
        self.countries[str(int(country_id))] = [
            round(float(np.clip(nx, 0.0, 1.0)), 4),
            round(float(np.clip(ny, 0.0, 1.0)), 4),
        ]

    def apply_anchors(self, anchors: dict[int, tuple[float, float]]) -> None:
        self.countries = fit_affine_map_points(anchors)
        self.calibrated_anchors = {
            str(cid): [round(float(xy[0]), 4), round(float(xy[1]), 4)]
            for cid, xy in anchors.items()
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rois": self.rois,
            "buttons": self.buttons,
            "countries": self.countries,
            "calibrated_anchors": self.calibrated_anchors,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SteamLayoutProfile":
        prof = cls(name=str(data.get("name", "custom")))
        if "rois" in data:
            prof.rois.update(data["rois"])
        if "buttons" in data:
            prof.buttons.update(data["buttons"])
        if "countries" in data:
            prof.countries.update(data["countries"])
        if "calibrated_anchors" in data:
            prof.calibrated_anchors = dict(data["calibrated_anchors"])
        return prof

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "SteamLayoutProfile":
        p = Path(path)
        if not p.exists():
            return cls()
        with p.open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
