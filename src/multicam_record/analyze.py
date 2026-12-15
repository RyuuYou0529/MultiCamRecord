"""Offline multi-view consistency, sync precision, drop, and pacing uniformity analyzer for 3D reconstruction."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

# Redirect Matplotlib font/config cache into OS temp BEFORE importing matplotlib
# so ~/.matplotlib is never created in the user's home directory.
_MPL_CACHE_DIR = Path(tempfile.gettempdir()) / "multicam_mpl"
_MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE_DIR))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .session import SessionReader  # noqa: E402


def _max_burst_runs(missing_mask: np.ndarray) -> tuple[int, list[tuple[int, int]]]:
    """Return (max_burst_len, [(one_based_start_pulse, length), ...]) from a boolean missing mask."""
    if not len(missing_mask) or not np.any(missing_mask):
        return 0, []
    padded = np.concatenate(([False], missing_mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    starts = edges[0::2]
    ends = edges[1::2]
    lengths = ends - starts
    max_len = int(lengths.max()) if len(lengths) else 0
    events = [(int(s + 1), int(ln)) for s, ln in zip(starts[:20], lengths[:20])]
    return max_len, events


def _envelope_series(x: np.ndarray, y: np.ndarray, max_bins: int = 1200):
    """Downsample long multi-hour traces into (bin_x, median_y, min_y, max_y) without losing extreme spikes."""
    n = len(x)
    if n <= max_bins:
        return x, y, y, y
    edges = np.linspace(0, n, max_bins + 1, dtype=int)
    bx, bmed, bmin, bmax = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        seg_y = y[a:b]
        bx.append(float(x[(a + b) // 2]))
        bmed.append(float(np.median(seg_y)))
        bmin.append(float(np.min(seg_y)))
        bmax.append(float(np.max(seg_y)))
    return np.asarray(bx), np.asarray(bmed), np.asarray(bmin), np.asarray(bmax)


def _analyze_core(
    session_path: str | Path,
    *,
    reader: SessionReader | None = None,
    preloaded: dict[str, dict[str, np.ndarray]] | None = None,
):
    spath = Path(session_path).resolve()
    if not spath.exists():
        raise FileNotFoundError(f"Session not found: {spath}")

    owns_reader = reader is None
    if reader is None:
        reader = SessionReader(spath)
    try:
        ra = getattr(reader, "root_attrs", None) or dict(reader.root.attrs)
        names = list(reader.names)
        num_cams = len(names)
        sync_mode = str(ra.get("sync_mode", "daisy_chain"))
        target_fps = float(ra.get("target_fps", 30.0))
        nominal_period_ms = 1000.0 / max(0.1, target_fps)
        nominal_period_ns = 1e9 / max(0.1, target_fps)
        pulses_attr = int(ra.get("pulses_sent", 0))

        # Load all 1D columns (or reuse preloaded arrays from Inspector with zero extra I/O)
        cam_attrs = {}
        cam_hw = {}
        cam_host = {}
        cam_fid = {}
        cam_tid = {}
        cam_shards = {}
        cam_chunks = {}
        pre_hw = (preloaded or {}).get("hw_times") or {}
        pre_host = (preloaded or {}).get("host_times") or {}
        pre_fid = (preloaded or {}).get("frame_ids") or {}
        pre_tid = (preloaded or {}).get("triggers") or {}
        for n in names:
            cached_attrs = getattr(reader, "_cam_attrs", None)
            cam_attrs[n] = dict(cached_attrs[n]) if (cached_attrs and n in cached_attrs) else dict(reader.cameras[n].attrs)
            cam_hw[n] = (
                pre_hw[n].astype(np.int64, copy=False)
                if n in pre_hw
                else reader.column(n, "hardware_time_ns").astype(np.int64, copy=False)
            )
            cam_host[n] = (
                pre_host[n].astype(np.int64, copy=False)
                if n in pre_host
                else reader.column(n, "host_monotonic_ns").astype(np.int64, copy=False)
            )
            cam_fid[n] = (
                pre_fid[n].astype(np.int64, copy=False)
                if n in pre_fid
                else reader.column(n, "camera_frame_id").astype(np.int64, copy=False)
            )
            cam_tid[n] = (
                pre_tid[n].astype(np.int64, copy=False)
                if n in pre_tid
                else reader.column(n, "trigger_id").astype(np.int64, copy=False)
            )
            f_arr = getattr(reader, "_frame_arrays", {}).get(n) or reader.cameras[n]["frames"]
            cam_shards[n] = list(getattr(f_arr, "shards", None) or [])
            cam_chunks[n] = list(getattr(f_arr, "chunks", None) or [])
    finally:
        if owns_reader:
            reader.close()

    max_tid = max((int(t.max()) for t in cam_tid.values() if len(t)), default=0)
    total_pulses = max(pulses_attr, max_tid) if sync_mode != "independent" else 0

    # ------------------------------------------------------------------
    # 1. Cross-View Parameter Consistency
    # ------------------------------------------------------------------
    param_rows = {}
    rois, binnings, bits_set, shutters, exposures = [], [], set(), set(), []
    for n in names:
        ca = cam_attrs[n]
        roi = tuple(ca.get("roi") or (0, 0, 0, 0))
        binning = tuple(ca.get("binning") or (1, 1, "sum"))
        bits = int(ca.get("bits", 16))
        shutter = str(ca.get("shutter_mode", ""))
        exp_ms = float(ca.get("effective_exposure_ms", 0.0))
        del_ms = float(ca.get("effective_delay_ms", 0.0))
        rate_mhz = round(float(ca.get("pixel_rate", 0)) / 1e6, 1)
        rois.append((roi[2], roi[3]))
        binnings.append(binning)
        bits_set.add(bits)
        shutters.add(shutter)
        exposures.append(exp_ms)
        param_rows[n] = {
            "serial": str(ca.get("serial", "")),
            "model": str(ca.get("model", "")),
            "roi": list(roi),
            "resolution": f"{roi[2]}x{roi[3]}",
            "binning": list(binning),
            "bits": bits,
            "shutter_mode": shutter,
            "pixel_rate_mhz": rate_mhz,
            "effective_exposure_ms": round(exp_ms, 3),
            "effective_delay_ms": round(del_ms, 3),
            "committed": int(len(cam_hw[n])),
            "shards": cam_shards[n],
            "chunks": cam_chunks[n],
        }

    exp_spread_ms = (max(exposures) - min(exposures)) if exposures else 0.0
    exp_midpoint_shift_ms = exp_spread_ms / 2.0
    parameter_summary = {
        "cameras": param_rows,
        "resolution_uniform": len(set(rois)) <= 1,
        "binning_uniform": len(set(binnings)) <= 1,
        "bits_uniform": len(bits_set) <= 1,
        "shutter_uniform": len(shutters) <= 1,
        "exposure_spread_ms": round(exp_spread_ms, 3),
        "exposure_midpoint_shift_ms": round(exp_midpoint_shift_ms, 3),
    }

    # ------------------------------------------------------------------
    # 2. Timestamp & Index Correspondence + Pairwise Sync Precision
    # ------------------------------------------------------------------
    pairwise_sync = {}
    plot_pairs = []
    any_step_slip = False

    if num_cams >= 2 and sync_mode != "independent" and total_pulses > 0:
        for i in range(num_cams):
            for j in range(i + 1, num_cams):
                na, nb = names[i], names[j]
                ta, tb = cam_tid[na], cam_tid[nb]
                hwa, hwb = cam_hw[na], cam_hw[nb]
                # Fast vectorized intersection on 1..total_pulses
                idx_a = np.full(total_pulses + 1, -1, dtype=np.int32)
                idx_b = np.full(total_pulses + 1, -1, dtype=np.int32)
                va = (ta >= 1) & (ta <= total_pulses)
                vb = (tb >= 1) & (tb <= total_pulses)
                idx_a[ta[va]] = np.flatnonzero(va)
                idx_b[tb[vb]] = np.flatnonzero(vb)
                common_pulses = np.flatnonzero((idx_a >= 0) & (idx_b >= 0))

                if len(common_pulses) >= 3:
                    ia = idx_a[common_pulses]
                    ib = idx_b[common_pulses]
                    use_hw = bool(np.all(hwa[ia] > 0) and np.all(hwb[ib] > 0))
                    clk_a = hwa[ia] if use_hw else cam_host[na][ia]
                    clk_b = hwb[ib] if use_hw else cam_host[nb][ib]

                    raw_diff_us = (clk_b - clk_a).astype(np.float64) / 1e3
                    p_float = common_pulses.astype(np.float64)
                    slope_us, intercept_us = np.polyfit(p_float, raw_diff_us, 1)
                    resid_us = raw_diff_us - (slope_us * p_float + intercept_us)
                    abs_r = np.abs(resid_us)
                    drift_ppm = (slope_us * 1e3) / nominal_period_ns * 1e6
                    step_slips = int(np.sum(abs_r > (nominal_period_ms * 400.0)))  # > 0.4 frame period in us
                    if step_slips > 0:
                        any_step_slip = True

                    key = f"{na}_vs_{nb}"
                    pairwise_sync[key] = {
                        "clock_source": "hardware_time_ns" if use_hw else "host_monotonic_ns",
                        "common_frames": int(len(common_pulses)),
                        "relative_crystal_drift_ppm": round(float(drift_ppm), 3),
                        "std_us": round(float(np.std(resid_us)), 2),
                        "p50_abs_us": round(float(np.median(abs_r)), 2),
                        "p95_abs_us": round(float(np.percentile(abs_r, 95)), 2),
                        "p99_abs_us": round(float(np.percentile(abs_r, 99)), 2),
                        "max_abs_us": round(float(np.max(abs_r)), 2),
                        "outliers_gt_500us": int(np.sum(abs_r > 500.0)),
                        "step_slip_frames": step_slips,
                    }
                    t_sec = (common_pulses - 1) / max(0.1, target_fps)
                    plot_pairs.append((f"{na} vs {nb}", t_sec, resid_us))

    expected_seq = np.arange(1, total_pulses + 1, dtype=np.int64) if total_pulses > 0 else np.array([], dtype=np.int64)
    direct_index_safe = bool(
        sync_mode != "independent"
        and total_pulses > 0
        and num_cams >= 1
        and not any_step_slip
        and all(len(cam_tid[n]) == total_pulses and np.array_equal(cam_tid[n], expected_seq) for n in names)
    )

    # ------------------------------------------------------------------
    # 3. Per-View Drop Audit & Multi-View 3D Completeness Yield
    # ------------------------------------------------------------------
    per_cam_drops = {}
    present_counts = np.zeros(total_pulses + 1, dtype=np.uint8) if total_pulses > 0 else np.zeros(0, dtype=np.uint8)
    drop_raster = {}

    for n in names:
        tid = cam_tid[n]
        fid = cam_fid[n]
        committed_n = len(tid)
        if sync_mode != "independent" and total_pulses > 0:
            seen = np.zeros(total_pulses + 1, dtype=bool)
            valid = tid[(tid >= 1) & (tid <= total_pulses)]
            seen[valid] = True
            present_counts[1:] += seen[1:].astype(np.uint8)
            missing_mask = ~seen[1:]
            missing_n = int(missing_mask.sum())
            max_burst, burst_list = _max_burst_runs(missing_mask)
            drop_pulses = np.flatnonzero(missing_mask) + 1
            drop_raster[n] = (drop_pulses - 1) / max(0.1, target_fps)

            # Cause attribution at internal gaps + leading/trailing gaps
            untriggered_n = 0
            transport_n = 0
            if committed_n > 0:
                lead_miss = max(0, int(tid[0]) - 1)
                tail_miss = max(0, total_pulses - int(tid[-1]))
                untriggered_n += lead_miss + tail_miss
                if committed_n > 1:
                    dtid = np.diff(tid)
                    dfid = np.diff(fid)
                    gap_idx = np.flatnonzero(dtid > 1)
                    for gi in gap_idx:
                        missed_k = int(dtid[gi] - 1)
                        cam_jump = max(0, int(dfid[gi] - 1))
                        tr_lost = min(missed_k, cam_jump)
                        transport_n += tr_lost
                        untriggered_n += missed_k - tr_lost
            else:
                untriggered_n = total_pulses

            per_cam_drops[n] = {
                "committed": committed_n,
                "missing_count": missing_n,
                "drop_rate_pct": round(100.0 * missing_n / total_pulses, 4),
                "max_burst_drop": max_burst,
                "untriggered_or_busy_drops": untriggered_n,
                "transport_or_host_drops": transport_n,
                "burst_events_first_20": [
                    {"start_pulse": p, "length": ln, "time_s": round((p - 1) / max(0.1, target_fps), 3)}
                    for p, ln in burst_list
                ],
            }
        else:
            dfid = np.diff(fid) if committed_n > 1 else np.array([], dtype=np.int64)
            fid_drops = int(np.sum(np.maximum(0, dfid - 1)))
            per_cam_drops[n] = {
                "committed": committed_n,
                "missing_count": fid_drops,
                "drop_rate_pct": round(100.0 * fid_drops / max(1, committed_n + fid_drops), 4),
                "max_burst_drop": int(np.max(dfid - 1)) if len(dfid) else 0,
                "untriggered_or_busy_drops": 0,
                "transport_or_host_drops": fid_drops,
                "burst_events_first_20": [],
            }

    multi_view_yield = {}
    if sync_mode != "independent" and total_pulses > 0:
        c_vec = present_counts[1:]
        all_valid_mask = c_vec == num_cams
        all_valid_n = int(np.sum(all_valid_mask))
        tri_valid_n = int(np.sum(c_vec >= min(2, num_cams)))
        zero_valid_n = int(np.sum(c_vec == 0))
        partial_n = int(total_pulses - all_valid_n - zero_valid_n)

        valid_indices = np.flatnonzero(all_valid_mask)
        if len(valid_indices) >= 2:
            max_step_pulses = int(np.max(np.diff(valid_indices)))
            max_gap_ms = round(max_step_pulses * nominal_period_ms, 3)
        elif len(valid_indices) == 1:
            max_gap_ms = round(total_pulses * nominal_period_ms, 3)
        else:
            max_gap_ms = round(total_pulses * nominal_period_ms, 3)

        multi_view_yield = {
            "total_pulses": total_pulses,
            "active_views": num_cams,
            "all_views_valid_pulses": all_valid_n,
            "all_views_valid_pct": round(100.0 * all_valid_n / total_pulses, 4),
            "triangulatable_2plus_pulses": tri_valid_n,
            "triangulatable_2plus_pct": round(100.0 * tri_valid_n / total_pulses, 4),
            "partial_views_pulses": partial_n,
            "zero_views_pulses": zero_valid_n,
            "max_reconstruction_gap_ms": max_gap_ms,
        }

    # ------------------------------------------------------------------
    # 4. Temporal Pacing Uniformity & Multi-View Lockstep
    # ------------------------------------------------------------------
    per_cam_uniformity = {}
    fps_1s_traces = {}
    ifi_dev_samples = {}
    duration_s = 0.0

    for n in names:
        ca = cam_attrs[n]
        cam_nom_fps = float(ca.get("target_fps", target_fps)) if sync_mode == "independent" else target_fps
        cam_nom_ms = 1000.0 / max(0.1, cam_nom_fps)
        hw = cam_hw[n]
        host = cam_host[n]
        tid = cam_tid[n]
        clk = hw if (len(hw) and np.all(hw > 0)) else host

        if len(clk) >= 2:
            rel_s = (clk - clk[0]).astype(np.float64) / 1e9
            span_s = float(rel_s[-1])
            duration_s = max(duration_s, span_s)
            dt_all_ms = np.diff(clk).astype(np.float64) / 1e6
            if sync_mode != "independent" and len(tid) == len(clk):
                contig = np.diff(tid) == 1
                dt_c = dt_all_ms[contig] if np.any(contig) else dt_all_ms
                total_intervals = float(tid[-1] - tid[0]) if tid[-1] > tid[0] else float(len(clk) - 1)
            else:
                dt_c = dt_all_ms
                total_intervals = float(len(clk) - 1)

            dev_ms = dt_c - cam_nom_ms
            ifi_dev_samples[n] = dev_ms
            actual_fps = (total_intervals / span_s) if span_s > 0 else 0.0
            drift_ppm = ((actual_fps - cam_nom_fps) / cam_nom_fps * 1e6) if cam_nom_fps > 0 else 0.0

            # 1-second & 60-second windowed effective FPS via continuous cumulative frame-phase
            # interpolation F(t): avoids discrete Vernier +1 FPS spikes when hardware cadence is
            # e.g. 30.0047 Hz instead of 30.0000 Hz, while preserving exact frame drops & stalls.
            quantum_s = 1.0 / max(0.1, cam_nom_fps)
            tail_dt_s = (float(np.median(dt_c)) / 1000.0) if len(dt_c) else quantum_s
            lead_miss_n = (
                max(0, int(tid[0]) - 1)
                if (sync_mode != "independent" and len(tid) == len(clk) and total_pulses > 0)
                else 0
            )
            tail_miss_n = (
                max(0, total_pulses - int(tid[-1]))
                if (sync_mode != "independent" and len(tid) == len(clk) and total_pulses > 0)
                else 0
            )
            t_rel = lead_miss_n * quantum_s + rel_s
            knot_t = np.maximum.accumulate(np.concatenate([t_rel, [t_rel[-1] + tail_dt_s]]))
            knot_f = np.arange(len(clk) + 1, dtype=np.float64)
            total_span_s = float(knot_t[-1] + tail_miss_n * quantum_s)
            duration_s = max(duration_s, total_span_s)

            full_secs = int(np.floor(total_span_s))
            rem_s = total_span_s - full_secs
            edges = np.arange(full_secs + 1, dtype=np.float64)
            if rem_s >= 0.5:
                edges = np.append(edges, total_span_s)
            if len(edges) >= 2:
                sec_bins = np.diff(np.interp(edges, knot_t, knot_f)) / np.diff(edges)
                fps_1s_traces[n] = sec_bins
                w1_stats = {
                    "windows": int(len(sec_bins)),
                    "min_fps": round(float(sec_bins.min()), 2),
                    "mean_fps": round(float(sec_bins.mean()), 3),
                    "std_fps": round(float(sec_bins.std()), 3),
                    "max_fps": round(float(sec_bins.max()), 2),
                }
            else:
                w1_stats = None

            n_1s = len(fps_1s_traces.get(n, ()))
            full_mins = n_1s // 60
            if full_mins >= 2 and n in fps_1s_traces:
                min_bins = fps_1s_traces[n][: full_mins * 60].reshape(full_mins, 60).mean(axis=1)
                w60_stats = {
                    "windows": full_mins,
                    "min_fps": round(float(min_bins.min()), 3),
                    "mean_fps": round(float(min_bins.mean()), 4),
                    "std_fps": round(float(min_bins.std()), 4),
                    "max_fps": round(float(min_bins.max()), 3),
                }
            else:
                w60_stats = None

            per_cam_uniformity[n] = {
                "nominal_fps": cam_nom_fps,
                "nominal_period_ms": round(cam_nom_ms, 4),
                "actual_mean_fps": round(actual_fps, 5),
                "clock_drift_ppm": round(drift_ppm, 2),
                "projected_8h_drift_s": round(abs(drift_ppm) * 1e-6 * 28800.0, 3),
                "ifi_contiguous_count": int(len(dt_c)),
                "ifi_mean_ms": round(float(dt_c.mean()), 4),
                "ifi_std_us": round(float(dt_c.std() * 1000.0), 2),
                "ifi_p01_ms": round(float(np.percentile(dt_c, 1)), 4),
                "ifi_p50_ms": round(float(np.median(dt_c)), 4),
                "ifi_p99_ms": round(float(np.percentile(dt_c, 99)), 4),
                "ifi_min_ms": round(float(dt_c.min()), 4),
                "ifi_max_ms": round(float(dt_c.max()), 4),
                "ifi_max_abs_dev_ms": round(float(np.max(np.abs(dev_ms))), 4),
                "ifi_outliers_gt_1ms_pct": round(100.0 * float(np.mean(np.abs(dev_ms) > 1.0)), 4),
                "window_1s": w1_stats,
                "window_60s": w60_stats,
            }
        else:
            per_cam_uniformity[n] = {"committed": len(clk), "note": "Insufficient frames (<2)"}

    max_1s_spread = 0.0
    if len(fps_1s_traces) >= 2 and sync_mode != "independent":
        min_w = min(len(v) for v in fps_1s_traces.values())
        if min_w >= 1:
            stacked = np.stack([v[:min_w] for v in fps_1s_traces.values()], axis=0)
            max_1s_spread = float(np.max(stacked.max(axis=0) - stacked.min(axis=0)))

    # ------------------------------------------------------------------
    # Verdict & Actionable Diagnostics
    # ------------------------------------------------------------------
    state_str = str(ra.get("state", "unknown"))
    notes = []
    verdict = "PASS"

    if state_str == "interrupted" or any(len(cam_hw[n]) == 0 for n in names):
        verdict = "FAIL"
        notes.append(f"Session state is '{state_str}' or a camera recorded 0 frames.")
    if any_step_slip:
        verdict = "FAIL"
        notes.append("Detected inter-camera timestamp step slip (>0.4 frame period).")
    if multi_view_yield and multi_view_yield["all_views_valid_pct"] < 95.0:
        verdict = "FAIL"
        notes.append(f"All-views-valid yield is low ({multi_view_yield['all_views_valid_pct']:.2f}%).")

    if verdict != "FAIL":
        if sync_mode != "independent" and not direct_index_safe:
            verdict = "WARN"
            notes.append("Missed triggers present: align views by trigger_id rather than raw frame index.")
        max_sync_us = max((v["max_abs_us"] for v in pairwise_sync.values()), default=0.0)
        if max_sync_us > 1000.0:
            verdict = "WARN"
            notes.append(f"Peak inter-camera sync residual reached {max_sync_us:.1f} us (>1 ms).")
        max_out_pct = max((v.get("ifi_outliers_gt_1ms_pct", 0.0) for v in per_cam_uniformity.values()), default=0.0)
        if max_out_pct > 1.0:
            verdict = "WARN"
            notes.append(f"Inter-frame interval jitter >1 ms occurred on {max_out_pct:.2f}% of frames.")
        if exp_midpoint_shift_ms > 2.5:
            notes.append(
                f"Exposure spread creates a {exp_midpoint_shift_ms:.2f} ms exposure-midpoint offset across views."
            )

    if not notes:
        notes.append("All views are hardware-aligned, uniform in cadence, and safe for direct-index 3D triangulation.")

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "session_path": str(spath),
        "session_name": spath.name,
        "verdict": verdict,
        "notes": notes,
        "overview": {
            "state": state_str,
            "reason": ra.get("reason", ""),
            "sync_mode": sync_mode,
            "target_fps": target_fps,
            "duration_s": round(duration_s, 3),
            "pulses_sent": total_pulses,
            "direct_index_safe": direct_index_safe,
            "max_1s_cross_view_fps_spread": round(max_1s_spread, 2),
        },
        "parameters": parameter_summary,
        "correspondence": {
            "direct_index_safe": direct_index_safe,
            "pairwise_sync": pairwise_sync,
        },
        "drops_and_yield": {
            "per_camera": per_cam_drops,
            "multi_view_yield": multi_view_yield,
        },
        "uniformity": per_cam_uniformity,
    }

    return spath, report, names, fps_1s_traces, ifi_dev_samples, plot_pairs, drop_raster


def compute_session_analysis(
    session_path: str | Path,
    *,
    reader: SessionReader | None = None,
    preloaded: dict[str, dict[str, np.ndarray]] | None = None,
) -> tuple[dict, str]:
    """Compute in-memory session audit report and formatted summary without writing files."""
    _, report, *_ = _analyze_core(session_path, reader=reader, preloaded=preloaded)
    return report, format_analysis_report(report)


def analyze_session(
    session_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    reader: SessionReader | None = None,
    preloaded: dict[str, dict[str, np.ndarray]] | None = None,
) -> tuple[dict, str, Path, Path]:
    """
    Analyze a `.zarr` session for multi-view 3D reconstruction readiness:
      1. Cross-view parameter consistency & exposure-midpoint shift
      2. Timestamp & trigger_id correspondence (`DIRECT_INDEX_SAFE` + pairwise sync residuals)
      3. Per-view drop attribution & multi-view triangulation completeness yield
      4. Micro IFI jitter, macro 1s/60s windowed FPS uniformity & clock drift
    """
    spath, report, names, fps_1s_traces, ifi_dev_samples, plot_pairs, drop_raster = _analyze_core(
        session_path, reader=reader, preloaded=preloaded
    )

    target_dir = Path(out_dir).resolve() if out_dir else spath
    target_dir.mkdir(parents=True, exist_ok=True)
    if target_dir == spath:
        json_path = target_dir / "analysis.json"
        png_path = target_dir / "analysis.png"
    else:
        json_path = target_dir / f"{spath.stem}_analysis.json"
        png_path = target_dir / f"{spath.stem}_analysis.png"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _render_summary_plot(
        png_path,
        report=report,
        names=names,
        fps_1s_traces=fps_1s_traces,
        ifi_dev_samples=ifi_dev_samples,
        plot_pairs=plot_pairs,
        drop_raster=drop_raster,
    )
    text_summary = format_analysis_report(report, json_path=json_path, png_path=png_path)
    return report, text_summary, json_path, png_path


def _render_summary_plot(
    png_path: Path,
    *,
    report: dict,
    names: list[str],
    fps_1s_traces: dict[str, np.ndarray],
    ifi_dev_samples: dict[str, np.ndarray],
    plot_pairs: list[tuple[str, np.ndarray, np.ndarray]],
    drop_raster: dict[str, np.ndarray],
) -> None:
    ov = report["overview"]
    dur_s = max(1.0, float(ov["duration_s"]))
    if dur_s >= 7200:
        t_scale, t_unit = 3600.0, "Time (hours)"
    elif dur_s >= 180:
        t_scale, t_unit = 60.0, "Time (minutes)"
    else:
        t_scale, t_unit = 1.0, "Time (seconds)"

    fig, axes = plt.subplots(4, 1, figsize=(11, 11.5), dpi=130)
    palette = ["#1866af", "#d97706", "#0d9488", "#dc2626", "#7c3aed", "#475569"]

    fig.suptitle(
        f"MultiCam 3D Consistency Report  ·  {report['session_name']}  "
        f"[{report['verdict']} | DIRECT_INDEX_SAFE={'YES' if ov['direct_index_safe'] else 'NO'}]",
        fontsize=12.5,
        fontweight="bold",
        y=0.992,
    )

    # Panel 1: Windowed FPS Uniformity
    ax1 = axes[0]
    if fps_1s_traces:
        y_lo = float(ov["target_fps"])
        y_hi = float(ov["target_fps"])
        for idx, (n, vec) in enumerate(fps_1s_traces.items()):
            tx = (np.arange(len(vec), dtype=np.float64) + 0.5) / t_scale
            bx, bmed, bmin, bmax = _envelope_series(tx, vec, max_bins=900)
            col = palette[idx % len(palette)]
            ax1.plot(bx, bmed, label=f"{n} (1s FPS)", color=col, linewidth=1.3)
            if len(vec) > 900:
                ax1.fill_between(bx, bmin, bmax, color=col, alpha=0.15)
            if len(vec):
                y_lo = min(y_lo, float(np.min(vec)))
                y_hi = max(y_hi, float(np.max(vec)))
        ax1.axhline(ov["target_fps"], color="#64748b", linestyle="--", linewidth=1.0, label=f"Target ({ov['target_fps']:g} Hz)")
        pad = max(0.25, float(ov["target_fps"]) * 0.015, (y_hi - y_lo) * 0.20)
        ax1.set_ylim(max(0.0, y_lo - pad), y_hi + pad)
        ax1.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax1.legend(loc="lower right", fontsize=8.5, ncol=min(4, len(fps_1s_traces) + 1))
    else:
        ax1.text(0.5, 0.5, "Recording shorter than 1.0 s (see Panel 2 for per-frame intervals)", ha="center", va="center", transform=ax1.transAxes, color="#64748b")
    ax1.set_title("1. Temporal Pacing Uniformity (Windowed Effective FPS)", fontsize=10, fontweight="bold", loc="left")
    ax1.set_ylabel("FPS (Hz)")
    ax1.set_xlabel(t_unit)
    ax1.grid(True, linestyle=":", alpha=0.5)

    # Panel 2: Inter-Frame Interval Deviation Distribution (us / ms)
    ax2 = axes[1]
    if ifi_dev_samples:
        max_dev = max((float(np.max(np.abs(v))) for v in ifi_dev_samples.values() if len(v)), default=0.1)
        use_us = max_dev < 2.0
        unit_scale = 1000.0 if use_us else 1.0
        unit_lbl = "µs" if use_us else "ms"
        for idx, (n, dev_ms) in enumerate(ifi_dev_samples.items()):
            if not len(dev_ms):
                continue
            vals = dev_ms * unit_scale
            col = palette[idx % len(palette)]
            ax2.hist(vals, bins=min(60, max(12, int(np.sqrt(len(vals))))), alpha=0.45, color=col, label=f"{n} (σ={np.std(dev_ms)*1000:.1f} µs)")
        ax2.axvline(0.0, color="#334155", linestyle="--", linewidth=1.0)
        ax2.set_xlabel(f"Δt_hw − Nominal Period ({unit_lbl})")
        ax2.legend(loc="upper right", fontsize=8.5)
    else:
        ax2.text(0.5, 0.5, "Insufficient contiguous intervals", ha="center", va="center", transform=ax2.transAxes, color="#64748b")
    ax2.set_title("2. Inter-Frame Interval (IFI) Jitter Distribution", fontsize=10, fontweight="bold", loc="left")
    ax2.set_ylabel("Frame Count")
    ax2.grid(True, linestyle=":", alpha=0.5)

    # Panel 3: Pairwise Inter-Camera Sync Residual over Time
    ax3 = axes[2]
    if plot_pairs:
        for idx, (label, t_sec, resid_us) in enumerate(plot_pairs):
            bx, bmed, bmin, bmax = _envelope_series(t_sec / t_scale, resid_us, max_bins=1000)
            col = palette[idx % len(palette)]
            ax3.plot(bx, bmed, color=col, linewidth=1.1, label=f"{label} (σ={np.std(resid_us):.1f} µs, max={np.max(np.abs(resid_us)):.1f} µs)")
            ax3.fill_between(bx, bmin, bmax, color=col, alpha=0.18)
        ax3.axhline(0.0, color="#334155", linestyle="--", linewidth=0.9)
        ax3.legend(loc="upper right", fontsize=8.5)
    else:
        msg = "Independent mode (unsynchronized)" if ov["sync_mode"] == "independent" else "Single camera or <3 common pulses"
        ax3.text(0.5, 0.5, msg, ha="center", va="center", transform=ax3.transAxes, color="#64748b")
    ax3.set_title("3. Cross-View Sync Residual (Crystal-Drift Corrected, µs)", fontsize=10, fontweight="bold", loc="left")
    ax3.set_ylabel("Residual (µs)")
    ax3.set_xlabel(t_unit)
    ax3.grid(True, linestyle=":", alpha=0.5)

    # Panel 4: Drop Events & Multi-View 3D Yield Timeline
    ax4 = axes[3]
    mv = report["drops_and_yield"]["multi_view_yield"]
    if drop_raster:
        any_drops = False
        for idx, n in enumerate(names):
            t_drops = drop_raster.get(n, np.array([]))
            if len(t_drops):
                any_drops = True
                ax4.scatter(
                    t_drops / t_scale,
                    np.full(len(t_drops), idx),
                    marker="|",
                    s=90,
                    color="#dc2626",
                    label="Missed pulse" if idx == 0 else None,
                )
            else:
                ax4.plot([0, dur_s / t_scale], [idx, idx], color="#16a34a", linewidth=2.2, alpha=0.65)
        ax4.set_yticks(range(len(names)))
        ax4.set_yticklabels(names)
        ax4.set_ylim(-0.6, max(0.6, len(names) - 0.4))
        yield_txt = (
            f"All-Views-Valid ({mv['active_views']}/{mv['active_views']}): "
            f"{mv['all_views_valid_pulses']:,}/{mv['total_pulses']:,} ({mv['all_views_valid_pct']:.3f}%)  ·  "
            f"Max 3D Gap: {mv['max_reconstruction_gap_ms']:.2f} ms"
            if mv
            else ""
        )
        if not any_drops:
            ax4.set_title(f"4. Multi-View Completeness — ZERO DROPS  ({yield_txt})", fontsize=10, fontweight="bold", loc="left", color="#15803d")
        else:
            ax4.set_title(f"4. Missed-Pulse Raster & Multi-View Completeness  ({yield_txt})", fontsize=10, fontweight="bold", loc="left", color="#b45309")
    else:
        ax4.text(0.5, 0.5, "Independent mode (no shared pulse timeline)", ha="center", va="center", transform=ax4.transAxes, color="#64748b")
        ax4.set_title("4. Multi-View Completeness", fontsize=10, fontweight="bold", loc="left")
    ax4.set_xlabel(t_unit)
    ax4.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(png_path)
    plt.close(fig)


def format_analysis_report(
    report: dict,
    *,
    json_path: Path | None = None,
    png_path: Path | None = None,
) -> str:
    ov = report["overview"]
    ps = report["parameters"]
    dy = report["drops_and_yield"]
    mv = dy["multi_view_yield"]
    lines = [
        f"=== MultiCam 3D Reconstruction Audit: {report['session_name']} ===",
        f"Verdict           : {report['verdict']}",
        f"State / Mode      : {ov['state']}  |  {ov['sync_mode']} @ {ov['target_fps']:g} Hz  |  Duration {ov['duration_s']:.2f} s",
        f"Direct-Index Safe : {'YES (frames[k] match 1-to-1 across all views)' if ov['direct_index_safe'] else 'NO (align views by trigger_id)'}",
    ]
    for note in report["notes"]:
        lines.append(f"Note              : {note}")

    lines.append("\n[1] Cross-View Parameters")
    lines.append(f"  {'View':<10} {'Model':<22} {'SN':<10} {'Resolution':<11} {'Bin':<6} {'Bits':<5} {'Exp(ms)':<9} {'Delay(ms)':<9} {'Saved':<8}")
    for n, p in ps["cameras"].items():
        b_str = f"{p['binning'][0]}x{p['binning'][1]}"
        lines.append(
            f"  {n:<10} {p['model'][:21]:<22} {p['serial']:<10} {p['resolution']:<11} {b_str:<6} "
            f"{p['bits']:<5} {p['effective_exposure_ms']:<9.3f} {p['effective_delay_ms']:<9.3f} {p['committed']:<8}"
        )
    lines.append(
        f"  Geometry Uniform: {ps['resolution_uniform']}  |  Exposure Midpoint Offset: {ps['exposure_midpoint_shift_ms']:.3f} ms"
    )

    lines.append("\n[2] Inter-Camera Timestamp Correspondence")
    pw = report["correspondence"]["pairwise_sync"]
    if pw:
        for pair, s in pw.items():
            lines.append(
                f"  {pair:<18} common={s['common_frames']:,}  std={s['std_us']:.2f} µs  "
                f"p99={s['p99_abs_us']:.2f} µs  max={s['max_abs_us']:.2f} µs  "
                f"drift={s['relative_crystal_drift_ppm']:+.2f} ppm  step_slips={s['step_slip_frames']}"
            )
    else:
        lines.append("  (Single camera or Independent mode)")

    lines.append("\n[3] Drops & Multi-View 3D Yield")
    for n, d in dy["per_camera"].items():
        lines.append(
            f"  {n:<10} saved={d['committed']:,}  drop={d['missing_count']} ({d['drop_rate_pct']:.4f}%)  "
            f"max_burst={d['max_burst_drop']}  [untriggered={d['untriggered_or_busy_drops']}, usb_host={d['transport_or_host_drops']}]"
        )
    if mv:
        lines.append(
            f"  All-Views-Valid ({mv['active_views']}/{mv['active_views']}): {mv['all_views_valid_pulses']:,}/{mv['total_pulses']:,} "
            f"({mv['all_views_valid_pct']:.4f}%)  |  Max 3D Gap: {mv['max_reconstruction_gap_ms']:.2f} ms"
        )

    lines.append("\n[4] Temporal Pacing Uniformity")
    for n, u in report["uniformity"].items():
        if "ifi_std_us" not in u:
            lines.append(f"  {n:<10} {u.get('note', '')}")
            continue
        w1 = u["window_1s"]
        w1_txt = f"1s_FPS=[{w1['min_fps']:.1f}, {w1['mean_fps']:.2f}±{w1['std_fps']:.2f}, {w1['max_fps']:.1f}]" if w1 else "1s_FPS=N/A"
        lines.append(
            f"  {n:<10} mean={u['actual_mean_fps']:.4f} Hz ({u['clock_drift_ppm']:+.1f} ppm)  "
            f"IFI_std={u['ifi_std_us']:.1f} µs  max|Δt-T0|={u['ifi_max_abs_dev_ms']:.3f} ms  {w1_txt}"
        )
    if ov["sync_mode"] != "independent" and len(report["uniformity"]) >= 2:
        lines.append(f"  Max 1s Cross-View FPS Spread: {ov['max_1s_cross_view_fps_spread']:.2f} FPS")

    if json_path is not None:
        lines.append(f"\nSaved JSON : {json_path}")
    if png_path is not None:
        lines.append(f"Saved Plot : {png_path}")
    return "\n".join(lines)
