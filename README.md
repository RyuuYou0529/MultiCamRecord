# MultiCamRecord

[简体中文](README.zh-CN.md)

Synchronized multi-camera acquisition (`Recorder`), playback/export (`Inspector`), and multi-view 3D consistency auditing (`analyze`) for **PCO.edge 4.2 / 5.5 USB** sCMOS cameras.

## Installation & CLI

```powershell
pip install -e .
multicam -h
multicam recorder
multicam inspector [session.zarr]
multicam analyze <session.zarr>
```

## Highlights

- **Workspace-Clean Architecture**: Rig profiles persist in `~/.multicam_record/rig.toml` (with one-click TOML import/export). Your chosen output root directory (`~/MultiCamData` by default) stores `[<prefix>_]<YYYYMMDD_HHMMSS>.zarr` sessions, `snapshots/`, and rotating logs in `logs/`.
- **Four Synchronization Modes**:
  1. **Daisy Chain (Default, Hardware Master–Slave)**: Head camera runs on its internal FPGA crystal clock (`auto sequence`) and drives downstream cameras via `SMA #4 Status Expos` → `SMA #1 Exp Trig In` (USB only starts/stops acquisition), with one-click chain topology detection.
  2. **Software**: Phase-locked workstation nanosecond grid with concurrent USB triggers and `trigger_id` tracking.
  3. **External (Pico GPIO)**: Hardware PIO pulse generator over USB serial (`GP1–GP5`, see [`firmware/pico`](firmware/pico/README.md)).
  4. **Independent**: Per-camera internal trigger with automatic exposure/delay budgeting.
- **Multi-Hour Sharded Zarr v3 Storage**: Shard-aligned batch writes (`shards=(128, H, W)`, inner `chunks=(4, H, W)`, `1.0×` write amplification) keep file counts low over 8+ hour sessions while preserving fast 4-frame random access.
- **3D Reconstruction Consistency Audit (`multicam analyze`)**: Audits cross-view parameter consistency, exposure-midpoint offsets, `DIRECT_INDEX_SAFE` correspondence, crystal-drift-corrected sync residuals (`µs`), drop attribution, multi-view triangulation yield, and windowed FPS uniformity (`analysis.json` + `analysis.png`).

## Data Schema (Zarr v3)

```text
[<prefix>_]<YYYYMMDD_HHMMSS>.zarr/
├── zarr.json                     # Root group attrs: schema_version=1, sync_mode, target_fps,
│                                 # period_us, pulses_sent, shard_frames=128, chunk_frames=4, ...
├── session_diag.json             # Instant post-recording health summary (<30 KB)
├── analysis.json                 # Generated/overwritten by `multicam analyze`
├── analysis.png                  # 4-panel multi-view consistency & uniformity plot
└── cameras/
    ├── zarr.json
    └── <view_name>/              # e.g. cam1, cam2, ...
        ├── zarr.json             # Camera attrs: serial, model, roi, binning, bits, black/white/gamma,
        │                         # effective_exposure_ms, effective_delay_ms, committed, ...
        ├── frames/               # uint16 | uint8, shape=(T, H, W), shards=(128, H, W),
        │   ├── zarr.json         # inner chunks=(4, H, W), Zstd(level=1)
        │   └── c/<s_idx>/0/0
        ├── hardware_time_ns/     # int64, shape=(T,), chunks=(65536,), fill=-1, Zstd(level=1)
        │   ├── zarr.json         # Camera RTC calendar timestamp (ns since 1970)
        │   └── c/<c_idx>
        ├── host_monotonic_ns/    # int64, shape=(T,), chunks=(65536,), fill=-1, Zstd(level=1)
        │   ├── zarr.json         # Workstation monotonic receive timestamp (ns)
        │   └── c/<c_idx>
        ├── camera_frame_id/      # int32, shape=(T,), chunks=(65536,), fill=-1, Zstd(level=1)
        │   ├── zarr.json         # Hardware 1-based image counter
        │   └── c/<c_idx>
        └── trigger_id/           # int32, shape=(T,), chunks=(65536,), fill=-1, Zstd(level=1)
            ├── zarr.json         # Global sync pulse index (1..N; -1 in Independent mode)
            └── c/<c_idx>
```

## Tests

```powershell
python -m unittest discover -s tests -v
```

## License

Released under the [GNU General Public License v3.0](LICENSE) (`GPL-3.0-only`).
