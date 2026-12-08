"""Cross-platform Steam Pass & Play vision + mouse/keyboard bridge for AlphaStruggle."""

from .calibration import SteamLayoutProfile, fit_affine_map_points
from .perception import DetectedButton, DetectedCard, DieRollReading, ScreenPerceptor
from .shadow_sync import ProposedAction, ShadowEngineBridge
from .window_io import SafeActuator, WindowRect, check_os_permissions, find_twilight_window

__all__ = [
    "DetectedButton",
    "DetectedCard",
    "DieRollReading",
    "ProposedAction",
    "SafeActuator",
    "ScreenPerceptor",
    "ShadowEngineBridge",
    "SteamLayoutProfile",
    "WindowRect",
    "check_os_permissions",
    "fit_affine_map_points",
    "find_twilight_window",
]
