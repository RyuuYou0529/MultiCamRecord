# MultiCamRecord

[简体中文](README.zh-CN.md)

Synchronized multi-camera acquisition (`Recorder`) and playback/export (`Inspector`) for **PCO.edge 4.2 / 5.5 USB** sCMOS cameras.

## Installation & Launch

```powershell
pip install -e .
multicam-recorder
multicam-inspector
```

Or launch via Python module entry points:

```powershell
python -m multicam_record.gui.recorder
python -m multicam_record.gui.inspector
```

## Highlights

- **Workspace-Clean Architecture**: Rig profiles persist in `~/.multicam_record/rig.toml` (with one-click TOML import/export). Your chosen output root directory (`~/MultiCamData` by default) serves as the workspace for `.zarr` sessions, `snapshots/`, and rotating diagnostics in `logs/`.
- **Four Synchronization Modes**:
  1. **Daisy Chain (Default)**: Hardware TTL cascade (`SMA #4 Status Expos` → `SMA #1 Exp Trig In`) with one-click chain topology detection.
  2. **Software**: Workstation precision phase clock with concurrent USB triggers and `trigger_id` tracking.
  3. **External (Pico GPIO)**: Hardware PIO pulse generator over USB serial (`GP1–GP5`, see [`firmware/pico`](firmware/pico/README.md)).
  4. **Independent**: Per-camera internal trigger with automatic exposure/delay budgeting.
- **Streamlined Controls & Live Diagnostics**: Sensor-aware centered ROI presets, `Mono16`/`Mono8` mapping with live histogram & auto-levels, Live snapshots, and a dedicated `Logs` tab with fixed live telemetry, scrolling event logs, post-session `*_diag.json` health reports, and one-click diagnostic bundle export.
- **Tolerant Zarr v3 Recording & MP4 Export**: Lossless Zstd compression, non-fatal missed-trigger tracking, and pulse/time-aligned playback and side-by-side MP4 export.

## Tests

```powershell
python -m unittest discover -s tests -v
```

## License

Released under the [GNU General Public License v3.0](LICENSE) (`GPL-3.0-only`).
