from dataclasses import dataclass, field, replace
from pathlib import Path
import tomllib

from .schema import (
    DEFAULT_BINNING,
    DEFAULT_FPS,
    DEFAULT_MANUAL_EXPOSURE_MS,
    DEFAULT_MARKER_US,
    MAX_MARKER_US,
    MIN_MARKER_US,
    CameraConfig,
    RecordingSettings,
    SyncSettings,
    clamp_fps,
    clean_view_name,
)

DEFAULT_RIG_PATH = Path.home() / ".multicam_record" / "rig.toml"
DEFAULT_WORKSPACE_DIR = Path.home() / "MultiCamData"


def workspace_logs_dir(workspace_folder: str | Path | None) -> Path:
    base = Path(str(workspace_folder).strip()) if (workspace_folder and str(workspace_folder).strip()) else DEFAULT_WORKSPACE_DIR
    return base / "logs"


def workspace_snapshots_dir(workspace_folder: str | Path | None) -> Path:
    base = Path(str(workspace_folder).strip()) if (workspace_folder and str(workspace_folder).strip()) else DEFAULT_WORKSPACE_DIR
    return base / "snapshots"

_PERSISTED_CAM_FIELDS = (
    "view_name",
    "active",
    "chain_order",
    "gpio_slot",
    "target_fps",
    "binning",
    "roi_preset",
    "roi",
    "bits",
    "auto_exposure",
    "exposure_ms",
    "delay_ms",
    "shutter_mode",
    "pixel_rate",
    "noise_filter",
    "lock_vertical_symmetry",
    "tags",
    "description",
)


@dataclass
class RigProfile:
    sync: SyncSettings = field(default_factory=SyncSettings)
    recording: RecordingSettings = field(
        default_factory=lambda: RecordingSettings(
            folder=str(DEFAULT_WORKSPACE_DIR),
            snapshot_folder=str(DEFAULT_WORKSPACE_DIR / "snapshots"),
        )
    )
    show_histogram: bool = True
    layout_mode: str = "grid"
    debug_mode: bool = False
    auto_levels_on_live: bool = True
    cameras: dict[str, dict] = field(default_factory=dict)

    def apply_to_camera(self, cfg: CameraConfig, default_index: int) -> CameraConfig:
        saved = self.cameras.get(str(cfg.serial))
        if not saved:
            return replace(
                cfg,
                view_name=clean_view_name(cfg.view_name, f"cam{default_index}"),
                chain_order=cfg.chain_order or default_index,
            )
        updates = {}
        for key in _PERSISTED_CAM_FIELDS:
            if key not in saved:
                continue
            val = saved[key]
            if key == "target_fps":
                updates[key] = clamp_fps(val)
            elif key == "binning" and isinstance(val, (list, tuple)) and len(val) == 3:
                updates[key] = (int(val[0]), int(val[1]), str(val[2]))
            elif key == "roi" and isinstance(val, (list, tuple)) and len(val) == 4:
                updates[key] = tuple(int(x) for x in val)
            elif key == "tags" and isinstance(val, (list, tuple)):
                updates[key] = [str(t) for t in val if str(t).strip()]
            else:
                updates[key] = val
        # Migrate legacy manual_delay field if auto_exposure wasn't stored yet
        if "auto_exposure" not in saved:
            updates["auto_exposure"] = not bool(saved.get("manual_delay", False))
        if not updates.get("view_name"):
            updates["view_name"] = f"cam{default_index}"
        if not updates.get("chain_order"):
            updates["chain_order"] = default_index
        return replace(cfg, **updates)

    def update_from_cameras(self, configs: list[CameraConfig]) -> None:
        for cfg in configs:
            entry = {k: getattr(cfg, k) for k in _PERSISTED_CAM_FIELDS}
            entry["target_fps"] = clamp_fps(cfg.target_fps)
            entry["binning"] = list(cfg.binning)
            entry["roi"] = list(cfg.roi)
            entry["model"] = cfg.model
            self.cameras[str(cfg.serial)] = entry


def _toml_val(val) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.6g}"
    if isinstance(val, str):
        escaped = val.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_toml_val(x) for x in val) + "]"
    raise TypeError(f"Unsupported TOML value: {val!r}")


def save_rig_profile(profile: RigProfile, path: str | Path = DEFAULT_RIG_PATH) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "[ui]",
        f"show_histogram = {_toml_val(bool(profile.show_histogram))}",
        f"layout_mode = {_toml_val(str(profile.layout_mode))}",
        f"debug_mode = {_toml_val(bool(profile.debug_mode))}",
        f"auto_levels_on_live = {_toml_val(bool(profile.auto_levels_on_live))}",
        "",
        "[sync]",
        f"mode = {_toml_val(str(profile.sync.mode))}",
        f"fps = {_toml_val(clamp_fps(profile.sync.fps))}",
        f"pico_port = {_toml_val(str(profile.sync.pico_port))}",
        f"pulse_us = {_toml_val(int(profile.sync.pulse_us))}",
        f"pico_channels = {_toml_val(list(profile.sync.pico_channels))}",
        f"marker_enabled = {_toml_val(bool(profile.sync.marker_enabled))}",
        f"marker_pulse_us = {_toml_val(int(profile.sync.marker_pulse_us))}",
        "",
        "[recording]",
        f"folder = {_toml_val(str(profile.recording.folder))}",
        f"snapshot_folder = {_toml_val(str(profile.recording.snapshot_folder))}",
        f"prefix = {_toml_val(str(profile.recording.prefix))}",
        f"seconds = {_toml_val(float(profile.recording.seconds))}",
        f"buffer_gib = {_toml_val(float(profile.recording.buffer_gib))}",
        f"compression = {_toml_val(bool(profile.recording.compression))}",
        "",
    ]
    for serial in sorted(profile.cameras):
        cam = profile.cameras[serial]
        lines.append(f"[cameras.{_toml_val(str(serial))}]")
        if "model" in cam:
            lines.append(f"model = {_toml_val(str(cam['model']))}")
        for key in _PERSISTED_CAM_FIELDS:
            if key in cam and cam[key] is not None:
                val = cam[key]
                if key in ("binning", "roi", "tags"):
                    val = list(val)
                lines.append(f"{key} = {_toml_val(val)}")
        lines.append("")
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest


def load_rig_profile(path: str | Path | None = None) -> RigProfile:
    target = Path(path) if path else DEFAULT_RIG_PATH
    profile = RigProfile()
    if not target.exists():
        return profile
    with target.open("rb") as fh:
        raw = tomllib.load(fh)
    ui = raw.get("ui", {})
    profile.show_histogram = bool(ui.get("show_histogram", True))
    profile.layout_mode = str(ui.get("layout_mode", "grid"))
    profile.debug_mode = bool(ui.get("debug_mode", False))
    profile.auto_levels_on_live = bool(ui.get("auto_levels_on_live", True))

    s = raw.get("sync", {})
    mode = str(s.get("mode", "daisy_chain"))
    if mode not in ("software", "daisy_chain", "pico", "independent"):
        mode = "daisy_chain"
    raw_marker_us = int(s.get("marker_pulse_us", DEFAULT_MARKER_US))
    marker_us = max(MIN_MARKER_US, min(MAX_MARKER_US, raw_marker_us))
    profile.sync = SyncSettings(
        mode=mode,
        fps=clamp_fps(s.get("fps", DEFAULT_FPS)),
        pico_port=str(s.get("pico_port", "")),
        pulse_us=int(s.get("pulse_us", 100)),
        pico_channels=[int(c) for c in s.get("pico_channels", [1])],
        marker_enabled=bool(s.get("marker_enabled", True)),
        marker_pulse_us=marker_us,
    )

    r = raw.get("recording", {})
    folder_val = str(r.get("folder", str(DEFAULT_WORKSPACE_DIR)))
    snap_default = str(workspace_snapshots_dir(folder_val))
    profile.recording = RecordingSettings(
        folder=folder_val,
        snapshot_folder=str(r.get("snapshot_folder", snap_default)),
        prefix=str(r.get("prefix", "")),
        seconds=float(r.get("seconds", 10.0)),
        buffer_gib=float(r.get("buffer_gib", 2.0)),
        compression=bool(r.get("compression", True)),
    )

    if "cameras" in raw and isinstance(raw["cameras"], dict):
        for serial, data in raw["cameras"].items():
            if isinstance(data, dict):
                profile.cameras[str(serial)] = dict(data)
    elif "views" in raw and isinstance(raw["views"], dict):
        for idx, (view_name, data) in enumerate(raw["views"].items(), start=1):
            serial = str(data.get("serial", "")).strip()
            if serial:
                profile.cameras[serial] = {
                    "view_name": clean_view_name(view_name, f"cam{idx}"),
                    "gpio_slot": int(data.get("gpio", 0)),
                    "chain_order": idx,
                    "active": True,
                    "auto_exposure": True,
                    "exposure_ms": DEFAULT_MANUAL_EXPOSURE_MS,
                    "target_fps": DEFAULT_FPS,
                    "binning": list(DEFAULT_BINNING),
                }
    return profile
