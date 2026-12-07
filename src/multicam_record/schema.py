from dataclasses import dataclass, field, replace
import re
import numpy as np

SCHEMA_VERSION = 1
MIN_FPS = 1
MAX_FPS = 35
DEFAULT_FPS = 30
MIN_GAMMA = 0.10
MAX_GAMMA = 4.00
DEFAULT_GAMMA = 1.00
DEFAULT_MANUAL_EXPOSURE_MS = 10.0
DEFAULT_BINNING = (2, 2, "sum")
DEFAULT_SHARD_FRAMES = 128
DEFAULT_CHUNK_FRAMES = 4
DEFAULT_TIME_CHUNK = 65536
TIME_FIELD_DTYPES = {
    "hardware_time_ns": "int64",
    "host_monotonic_ns": "int64",
    "camera_frame_id": "int32",
    "trigger_id": "int32",
}
TIME_FIELDS = tuple(TIME_FIELD_DTYPES.keys())

SYNC_MODES = (
    ("daisy_chain", "Daisy Chain"),
    ("software", "Software"),
    ("pico", "External"),
    ("independent", "Independent"),
)

ROI_PRESETS = (
    ("1024x1024", "1024 × 1024"),
    ("full", "Full Sensor"),
    ("512x512", "512 × 512"),
    ("custom", "Custom"),
)


def short_model_name(model: str) -> str:
    text = (model or "").strip()
    if text.lower().startswith("pco."):
        text = text[4:]
    for token in ("rolling shutter", "global shutter", "global reset", "USB 3.0", "USB"):
        text = re.sub(rf"\b{re.escape(token)}\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[_\s]+", " ", text).strip(" _-")
    return text or "PCO Camera"


def clean_view_name(name: str, fallback: str = "cam1") -> str:
    cleaned = re.sub(r"[^\w\-]+", "_", (name or "").strip()).strip("_")
    return cleaned or fallback


def ensure_unique_view_names(configs: list["CameraConfig"]) -> list["CameraConfig"]:
    used = set()
    out = []
    for idx, cfg in enumerate(configs, start=1):
        base = clean_view_name(cfg.view_name, f"cam{idx}")
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        out.append(replace(cfg, view_name=candidate) if candidate != cfg.view_name else cfg)
    return out


def clamp_fps(fps: int | float) -> int:
    return max(MIN_FPS, min(MAX_FPS, int(round(fps))))


def clamp_gamma(gamma: int | float) -> float:
    return round(max(MIN_GAMMA, min(MAX_GAMMA, float(gamma))), 2)


def auto_exposure_budget_ms(fps: int) -> float:
    """Target ~90% duty cycle with >= 2 ms trigger guard margin."""
    period_ms = 1000.0 / clamp_fps(fps)
    return max(0.1, min(period_ms * 0.90, period_ms - 2.0))


def shutter_options_for_model(model: str, current: str = "rolling shutter") -> list[str]:
    low = (model or "").lower()
    if "edge 5.5" in low:
        return ["rolling shutter", "global reset", "global shutter"]
    if "edge 4.2" in low:
        return ["rolling shutter", "global reset"]
    return [current] if current else ["rolling shutter"]


def centered_roi(
    max_width: int,
    max_height: int,
    binning: tuple[int, int, str],
    preset: str,
    desc: dict | None = None,
) -> tuple[int, int, int, int]:
    bx, by, _ = binning
    bw = max(1, max_width // bx)
    bh = max(1, max_height // by)
    if preset == "full":
        return (0, 0, bw, bh)
    target = 512 if preset == "512x512" else 1024
    tw = min(bw, target)
    th = min(bh, target)
    if desc:
        step_x, step_y = desc.get("roi steps", (4, 1))
        min_w = desc.get("min width", 64)
        min_h = desc.get("min height", 16)
        if bx == 1:
            tw = max(min_w, tw)
            if step_x > 1:
                tw = max(step_x, (tw // step_x) * step_x)
        if by == 1:
            th = max(min_h, th)
            if step_y > 1:
                th = max(step_y, (th // step_y) * step_y)
    tw = min(bw, tw)
    th = min(bh, th)
    x = (bw - tw) // 2
    y = (bh - th) // 2
    if desc:
        step_x, step_y = desc.get("roi steps", (4, 1))
        if bx == 1 and step_x > 1 and not desc.get("roi is horz symmetric"):
            x = (x // step_x) * step_x
        if by == 1 and step_y > 1 and not desc.get("roi is vert symmetric"):
            y = (y // step_y) * step_y
        if desc.get("roi is horz symmetric"):
            tw = bw - 2 * x
        if desc.get("roi is vert symmetric"):
            th = bh - 2 * y
    return (x, y, tw, th)


def detect_roi_preset(
    roi: tuple[int, int, int, int],
    max_width: int,
    max_height: int,
    binning: tuple[int, int, str],
    desc: dict | None = None,
) -> str:
    for key in ("1024x1024", "full", "512x512"):
        if tuple(roi) == centered_roi(max_width, max_height, binning, key, desc):
            return key
    return "custom"


def validate_hardware_roi(
    roi: tuple[int, int, int, int],
    binning: tuple[int, int, str],
    desc: dict,
    *,
    lock_vertical_symmetry: bool = False,
) -> None:
    bx, by, mode = binning
    modes = ("sum", "average") if desc.get("has average binning") else ("sum",)
    if bx not in desc.get("binning horz vec", (1, 2, 4)) or by not in desc.get("binning vert vec", (1, 2, 4)):
        raise ValueError(f"Unsupported binning: {bx}×{by}")
    if mode not in modes:
        raise ValueError(f"Unsupported binning mode: {mode}")
    width = desc["max width"] // bx
    height = desc["max height"] // by
    x, y, w, h = roi
    if min(x, y) < 0 or min(w, h) < 1 or x + w > width or y + h > height:
        raise ValueError(f"ROI {roi} exceeds sensor bounds {width}×{height}")
    steps = desc.get("roi steps", (4, 1))
    for start, size, full, axis, step, minimum, factor in (
        (x, w, width, "horz", steps[0], desc.get("min width", 64), bx),
        (y, h, height, "vert", steps[1], desc.get("min height", 16), by),
    ):
        if step == 0 and size != full:
            raise ValueError(f"Full-width ROI required on {axis} axis")
        if factor == 1 and (size < minimum or (step and (start % step or size % step))):
            raise ValueError(f"Invalid {axis} ROI: minimum {minimum}, step {step}")
        if desc.get(f"roi is {axis} symmetric") and 2 * start + size != full:
            raise ValueError(f"Centered symmetric ROI required on {axis} axis")
    if lock_vertical_symmetry and 2 * y + h != height:
        raise ValueError(f"Vertical ROI must be centered (Y = {(height - h) // 2})")


@dataclass
class CameraConfig:
    serial: str
    model: str = ""
    view_name: str = ""
    active: bool = True
    chain_order: int = 0
    gpio_slot: int = 0
    # Primary parameters
    target_fps: int = DEFAULT_FPS
    binning: tuple[int, int, str] = DEFAULT_BINNING
    roi_preset: str = "1024x1024"
    roi: tuple[int, int, int, int] = (0, 0, 1024, 1024)
    bits: int = 16
    black: int = 0
    white: int = 65535
    gamma: float = DEFAULT_GAMMA
    # Advanced parameters (Timing & Sensor)
    auto_exposure: bool = True
    exposure_ms: float = DEFAULT_MANUAL_EXPOSURE_MS
    delay_ms: float = 0.0
    shutter_mode: str = "rolling shutter"
    pixel_rate: int = 0
    noise_filter: str = "on"
    lock_vertical_symmetry: bool = True
    tags: list[str] = field(default_factory=list)
    description: str = ""
    # Hardware readback (runtime)
    effective_exposure_ms: float = 30.0
    effective_delay_ms: float = 0.0
    conversion_factor: float | None = None
    estimated_fps: float | None = None
    capabilities: dict = field(default_factory=dict, repr=False)
    online: bool = True


@dataclass
class SyncSettings:
    mode: str = "daisy_chain"
    fps: int = DEFAULT_FPS
    pico_port: str = ""
    pulse_us: int = 100
    pico_channels: list[int] = field(default_factory=lambda: [1])


@dataclass
class RecordingSettings:
    folder: str = ""
    snapshot_folder: str = ""
    prefix: str = ""
    seconds: float = 10.0
    buffer_gib: float = 2.0
    compression: bool = True


@dataclass
class Frame:
    pixels: np.ndarray
    hardware_time_ns: int
    host_monotonic_ns: int
    camera_frame_id: int
    trigger_id: int = -1
