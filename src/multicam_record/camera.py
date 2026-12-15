from calendar import timegm
from dataclasses import replace
from datetime import datetime, timezone
from threading import Lock, RLock
import time

from .diagnostics import DIAG
from .schema import (
    DEFAULT_FPS,
    CameraConfig,
    Frame,
    centered_roi,
    clamp_fps,
    compute_shared_auto_exposure_s,
    compute_single_auto_exposure_s,
    detect_roi_preset,
    ensure_unique_view_names,
    normalize_camera_order_and_names,
    shutter_options_for_model,
    validate_hardware_roi,
)


def _ensure_stopped(device) -> None:
    rec_stopped = False
    try:
        if getattr(device, "rec", None) is not None and getattr(device.rec, "recorder_handle", None) is not None:
            if device.rec.recorder_handle.value is not None:
                try:
                    device.rec.stop_record()
                    rec_stopped = True
                except Exception:
                    pass
                try:
                    device.rec.delete()
                except Exception:
                    pass
        else:
            device.stop()
            rec_stopped = True
    except Exception:
        pass
    if not rec_stopped:
        try:
            if device.sdk.get_recording_state()["recording state"] == "on":
                device.sdk.set_recording_state("off")
        except Exception:
            pass


def _read_shutter_mode(device) -> str:
    try:
        return device.sdk.get_camera_setup("shutter mode").get("setup", "rolling shutter")
    except Exception:
        return "rolling shutter"


_SDK_CONFIG_LOCK = RLock()


def _is_sdk_wrong_param(exc: Exception) -> bool:
    code = getattr(exc, "error_code", None)
    if code is not None and (int(code) & 0xFFFFFFFF) == 0xA00A3001:
        return True
    return "a00a3001" in str(exc).lower()


def _encode_pco_time(
    value_s: float,
    *,
    min_ns: int,
    max_ms: int,
    step_ns: int,
    allow_ns: bool,
    force_tb: str | None = None,
) -> tuple[int, str]:
    max_ns = max(min_ns, int(max_ms) * 1_000_000)
    target_ns = min(max(int(round(max(0.0, float(value_s)) * 1e9)), min_ns), max_ns)

    if force_tb == "ns" or (
        force_tb is None and allow_ns and 0 < step_ns < 1000 and target_ns <= 4_000_000
    ):
        return target_ns, "ns"

    min_us = (min_ns + 999) // 1000
    max_us = max(min_us, max_ns // 1000)
    target_us = min(max(int(round(target_ns / 1000.0)), min_us), max_us)
    if force_tb == "us" or (
        force_tb is None and step_ns < 1_000_000 and target_us <= 4_000_000
    ):
        return target_us, "us"

    min_ms_val = (min_ns + 999_999) // 1_000_000
    max_ms_val = max(min_ms_val, int(max_ms))
    target_ms = min(max(int(round(target_ns / 1_000_000.0)), min_ms_val), max_ms_val)
    return target_ms, "ms"


def _set_delay_exposure_seconds(
    device,
    *,
    delay_s: float | None = None,
    exposure_s: float | None = None,
    desc: dict | None = None,
    arm: bool = True,
) -> None:
    """
    Set hardware delay and/or exposure time via explicit timebases and arm the camera.
    Avoids pco-python 2.6 float-truncation and 'ns' delay-timebase bugs (0xa00a3001),
    with automatic timebase fallback for models that reject mixed or sub-ms delay bases.
    """
    if delay_s is None and exposure_s is None:
        return
    sdk = getattr(device, "sdk", None)
    if sdk is not None and hasattr(sdk, "get_delay_exposure_time") and hasattr(sdk, "set_delay_exposure_time"):
        info = desc if desc is not None else (getattr(device, "description", None) or {})
        raw_desc = getattr(device, "_camera_description", None) or {}
        min_exp_ns = (
            int(round(float(info["min exposure time"]) * 1e9))
            if "min exposure time" in info
            else int(raw_desc.get("Min Expos DESC", 100_000))
        )
        max_exp_ms = (
            int(round(float(info["max exposure time"]) * 1e3))
            if "max exposure time" in info
            else int(raw_desc.get("Max Expos DESC", 5000))
        )
        step_exp_ns = (
            int(round(float(info["min exposure step"]) * 1e9))
            if "min exposure step" in info
            else int(raw_desc.get("Min Expos Step DESC", 100))
        )
        min_del_ns = (
            int(round(float(info["min delay time"]) * 1e9))
            if "min delay time" in info
            else int(raw_desc.get("Min Delay DESC", 0))
        )
        max_del_ms = (
            int(round(float(info["max delay time"]) * 1e3))
            if "max delay time" in info
            else int(raw_desc.get("Max Delay DESC", 5000))
        )
        step_del_ns = (
            int(round(float(info["min delay step"]) * 1e9))
            if "min delay step" in info
            else int(raw_desc.get("Min Delay Step DESC", 1000))
        )

        de = sdk.get_delay_exposure_time()
        tb_scale = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3}
        eff_del_s = de["delay"] * tb_scale[de["delay timebase"]] if delay_s is None else float(delay_s)
        eff_exp_s = de["exposure"] * tb_scale[de["exposure timebase"]] if exposure_s is None else float(exposure_s)

        d_primary = _encode_pco_time(
            eff_del_s,
            min_ns=min_del_ns,
            max_ms=max_del_ms,
            step_ns=step_del_ns,
            allow_ns=False,
        )
        if exposure_s is None:
            e_val, e_tb = int(de["exposure"]), str(de["exposure timebase"])
            if e_tb == "ns" and step_exp_ns >= 1000:
                e_primary = _encode_pco_time(
                    e_val * 1e-9,
                    min_ns=min_exp_ns,
                    max_ms=max_exp_ms,
                    step_ns=step_exp_ns,
                    allow_ns=False,
                )
            else:
                e_primary = (e_val, e_tb)
        else:
            e_primary = _encode_pco_time(
                eff_exp_s,
                min_ns=min_exp_ns,
                max_ms=max_exp_ms,
                step_ns=step_exp_ns,
                allow_ns=True,
            )

        candidates: list[tuple[int, str, int, str]] = [(*d_primary, *e_primary)]

        # Fallback 1: unify to microsecond timebase (avoids mixed us/ns rejection on some pco.edge models)
        d_us = _encode_pco_time(
            eff_del_s, min_ns=min_del_ns, max_ms=max_del_ms, step_ns=step_del_ns, allow_ns=False, force_tb="us"
        )
        e_us = _encode_pco_time(
            eff_exp_s, min_ns=min_exp_ns, max_ms=max_exp_ms, step_ns=step_exp_ns, allow_ns=False, force_tb="us"
        )
        candidates.append((*d_us, *e_us))

        # Fallback 2: millisecond delay + microsecond exposure (for ms-only delay timebase)
        d_ms = _encode_pco_time(
            eff_del_s, min_ns=min_del_ns, max_ms=max_del_ms, step_ns=step_del_ns, allow_ns=False, force_tb="ms"
        )
        candidates.append((*d_ms, *e_us))

        # Fallback 3: both in milliseconds when exposure >= 1 ms
        if eff_exp_s >= 1e-3:
            e_ms = _encode_pco_time(
                eff_exp_s, min_ns=min_exp_ns, max_ms=max_exp_ms, step_ns=step_exp_ns, allow_ns=False, force_tb="ms"
            )
            candidates.append((*d_ms, *e_ms))

        tried: list[tuple[int, str, int, str]] = []
        last_exc: Exception | None = None
        for cand in candidates:
            if cand in tried:
                continue
            tried.append(cand)
            d_val, d_tb, e_val, e_tb = cand
            try:
                sdk.set_delay_exposure_time(d_val, d_tb, e_val, e_tb)
                if len(tried) > 1:
                    DIAG.debug(
                        "camera",
                        f"Timing fallback accepted on {getattr(device, 'camera_name', '?')} "
                        f"({getattr(device, 'camera_serial', '?')}): delay={d_val}{d_tb}, exp={e_val}{e_tb}",
                    )
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if not _is_sdk_wrong_param(exc):
                    raise
        if last_exc is not None:
            DIAG.error(
                "camera",
                f"set_delay_exposure_time rejected on {getattr(device, 'camera_name', '?')} "
                f"({getattr(device, 'camera_serial', '?')}): {last_exc}",
                tried=[f"d={d}{dtb}/e={e}{etb}" for d, dtb, e, etb in tried],
                limits={
                    "min_del_ns": min_del_ns,
                    "max_del_ms": max_del_ms,
                    "step_del_ns": step_del_ns,
                    "min_exp_ns": min_exp_ns,
                    "max_exp_ms": max_exp_ms,
                    "step_exp_ns": step_exp_ns,
                },
            )
            raise last_exc
        if arm and hasattr(sdk, "arm_camera"):
            sdk.arm_camera()
    else:
        patch = {}
        if exposure_s is not None:
            patch["exposure time"] = max(0.0, float(exposure_s))
        if delay_s is not None:
            patch["delay time"] = max(0.0, float(delay_s))
        if patch:
            device.configuration = patch


def _open_usb_camera(serial: int | None = None):
    import pco
    from pco.camera_exception import CameraException

    class UsbCamera(pco.Camera):
        def default_configuration(self):
            self.sdk.set_timeouts(command_timeout=2500, image_timeout=5000, transfer_timeout=500)

        def _update_auto_exposure(self, force: bool = False):
            # pco-python 2.6 unconditionally calls PCO_RecorderSetAutoExpRegions inside record(),
            # which fails with 0x80153004 ("Option is not available") in "fifo" mode.
            if not getattr(self, "_auto_exp_state", False):
                return
            try:
                super()._update_auto_exposure(force)
            except CameraException as exc:
                if (exc.error_code & 0xFFFFFFFF) == 0x80153004:
                    return
                raise

    kwargs = {"interface": "USB 3.0"}
    if serial is not None:
        kwargs["serial"] = int(serial)
    try:
        return UsbCamera(**kwargs)
    except CameraException as exc:
        if serial is None or ("timeout" not in str(exc).lower() and "a0342005" not in str(exc).lower()):
            raise
        time.sleep(0.25)
        return UsbCamera(**kwargs)


def _config_signature(
    cfg: CameraConfig,
    sync_mode: str,
    global_fps: int,
    *,
    is_chain_head: bool = False,
    shared_auto_exp_s: float | None = None,
) -> tuple:
    effective_rate = clamp_fps(cfg.target_fps if sync_mode == "independent" else global_fps)
    daisy_master = bool(sync_mode == "daisy_chain" and is_chain_head)
    shared_tag = round(shared_auto_exp_s, 6) if (cfg.auto_exposure and shared_auto_exp_s is not None) else None
    return (
        cfg.shutter_mode,
        cfg.binning,
        cfg.roi_preset,
        cfg.roi,
        cfg.pixel_rate,
        cfg.noise_filter,
        cfg.auto_exposure,
        round(cfg.exposure_ms, 5),
        round(cfg.delay_ms, 5),
        sync_mode,
        daisy_master,
        effective_rate if (cfg.auto_exposure or sync_mode == "independent" or daisy_master) else 0,
        shared_tag,
    )


class PcoCameraHandle:
    """Persistent wrapper around a single PCO.edge 4.2 / 5.5 USB camera with state caching."""

    def __init__(self, device, config: CameraConfig | None = None):
        self.device = device
        self._lock = Lock()
        self.serial = str(device.camera_serial)
        self.model = str(device.camera_name)
        self.actual_raw = {}
        self.preview_mode = True
        self._fifo_stream = False
        self.last_image_count = 0
        self.next_beat_ns = 0
        self._preview_recoveries = 0
        self._streaming = False
        self._halted = False
        self._applied_sig: tuple | None = None
        self._ceiling_sig: tuple | None = None
        self._ceiling_fps: float | None = None
        self._hwio_sig: tuple | None = None
        self._trigger_cached: str | None = None
        self._base_io_initialized = False
        self._clock_synced = False
        self.config = config or CameraConfig(serial=self.serial, model=self.model)

    def is_alive(self) -> bool:
        try:
            self.device.sdk.get_recording_state()
            return True
        except Exception:
            return False

    def _stop_if_needed(self) -> None:
        if self._streaming:
            _ensure_stopped(self.device)
            self._streaming = False

    def _init_static_acquisition_flags(self) -> None:
        """One-time setup for acquire mode, metadata/timestamp, and LSB bit alignment."""
        if self._base_io_initialized:
            return
        desc = self.device.description
        conf = self.actual_raw or self.device.configuration
        patch = {}
        if desc.get("has acquire") and conf.get("acquire") != "auto":
            patch["acquire"] = "auto"
        if desc.get("has metadata"):
            if conf.get("metadata") != "on":
                patch["metadata"] = "on"
        elif desc.get("has timestamp"):
            if conf.get("timestamp") != "binary":
                patch["timestamp"] = "binary"
        if patch:
            self.device.configuration = patch
        try:
            self.device.sdk.set_bit_alignment("LSB")
        except Exception:
            pass
        self._trigger_cached = conf.get("trigger")
        self._base_io_initialized = True

    def prepare_default_preset(self, fps: int = DEFAULT_FPS) -> CameraConfig:
        """Populate default 2x2 sum + 1024x1024 centered ROI target without redundant hardware writes."""
        _ensure_stopped(self.device)
        self._streaming = False
        self.readback()
        desc = self.device.description
        bx = 2 if 2 in desc.get("binning horz vec", (1, 2)) else 1
        by = 2 if 2 in desc.get("binning vert vec", (1, 2)) else 1
        binning = (bx, by, "sum")
        roi = centered_roi(desc["max width"], desc["max height"], binning, "1024x1024", desc)
        rates = desc.get("pixelrates") or []
        self.config = replace(
            self.config,
            binning=binning,
            roi_preset="1024x1024",
            roi=roi,
            auto_exposure=True,
            target_fps=clamp_fps(fps),
            pixel_rate=max(rates) if rates else 0,
        )
        return self.config

    def apply_initial_preset(self, fps: int = DEFAULT_FPS) -> CameraConfig:
        """Configure newly discovered camera to 2x2 sum + 1024x1024 centered ROI + Auto Exposure."""
        self.prepare_default_preset(fps=fps)
        return self.apply_config(self.config, sync_mode="daisy_chain", global_fps=fps)

    def readback(self, *, intrinsic_ceiling_fps: float | None = None) -> CameraConfig:
        conf = self.device.configuration
        self.actual_raw = conf
        self._trigger_cached = conf.get("trigger")
        desc = self.device.description
        x0, y0, x1, y1 = conf["roi"]
        roi = (x0 - 1, y0 - 1, x1 - x0 + 1, y1 - y0 + 1)
        binning = tuple(conf["binning"])
        exp_ms = float(conf["exposure time"]) * 1000.0
        delay_ms = float(conf.get("delay time", 0.0)) * 1000.0
        est_fps = intrinsic_ceiling_fps
        if est_fps is None:
            try:
                coc_s = float(self.device.sdk.get_coc_runtime().get("coc runtime", 0.0))
                base_s = max(0.0, coc_s - delay_ms / 1000.0)
                if base_s > 0:
                    est_fps = 1.0 / base_s
                elif coc_s > 0:
                    est_fps = 1.0 / coc_s
            except Exception:
                pass
        preset = detect_roi_preset(roi, desc["max width"], desc["max height"], binning, desc)
        noise_filter = conf.get("noise filter", self.config.noise_filter)
        self.config = replace(
            self.config,
            serial=self.serial,
            model=self.model,
            effective_exposure_ms=exp_ms,
            exposure_ms=exp_ms if not self.config.auto_exposure else self.config.exposure_ms,
            effective_delay_ms=delay_ms,
            delay_ms=delay_ms if not self.config.auto_exposure else self.config.delay_ms,
            binning=binning,
            roi=roi,
            roi_preset=preset if self.config.roi_preset != "custom" or preset != "custom" else "custom",
            pixel_rate=conf["pixel rate"],
            conversion_factor=conf.get("conversion factor"),
            noise_filter=noise_filter,
            shutter_mode=_read_shutter_mode(self.device),
            capabilities=desc,
            estimated_fps=est_fps,
            online=True,
        )
        return self.config

    def _switch_shutter(self, mode: str) -> None:
        opts = shutter_options_for_model(self.model, _read_shutter_mode(self.device))
        if mode not in opts:
            raise ValueError(f"{self.serial}: unsupported shutter {mode}")
        _ensure_stopped(self.device)
        self._streaming = False
        self.device.sdk.set_timeouts(command_timeout=2000)
        self.device.sdk.set_camera_setup("shutter mode", mode)
        self.device.sdk.reboot_camera()
        try:
            self.device.close()
        except Exception:
            pass
        deadline = time.monotonic() + 35.0
        while True:
            time.sleep(1.0)
            try:
                self.device = _open_usb_camera(int(self.serial))
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"{self.serial}: reconnect timed out after reboot")
        if _read_shutter_mode(self.device) != mode:
            raise RuntimeError(f"{self.serial}: failed to enter {mode}")
        self._applied_sig = None
        self._ceiling_sig = None
        self._ceiling_fps = None
        self._hwio_sig = None
        self._trigger_cached = None
        self._base_io_initialized = False
        self._clock_synced = False
        self.actual_raw = {}

    def apply_config(
        self,
        target: CameraConfig,
        sync_mode: str = "daisy_chain",
        global_fps: int = DEFAULT_FPS,
        *,
        is_chain_head: bool = False,
        shared_auto_exp_s: float | None = None,
    ) -> CameraConfig:
        with _SDK_CONFIG_LOCK, self._lock:
            self._stop_if_needed()
            current_shutter = self.config.shutter_mode if self.actual_raw else _read_shutter_mode(self.device)
            if target.shutter_mode and target.shutter_mode != "Not reported" and target.shutter_mode != current_shutter:
                if _read_shutter_mode(self.device) != target.shutter_mode:
                    self._switch_shutter(target.shutter_mode)

            desc = self.device.description
            bx, by, bmode = target.binning
            if target.roi_preset in ("1024x1024", "full", "512x512"):
                roi = centered_roi(desc["max width"], desc["max height"], target.binning, target.roi_preset, desc)
            else:
                roi = target.roi
            validate_hardware_roi(
                roi,
                target.binning,
                desc,
                lock_vertical_symmetry=bool(target.lock_vertical_symmetry and target.roi_preset != "custom")
                or bool(target.lock_vertical_symmetry and desc.get("roi is vert symmetric")),
            )

            pixel_rate = target.pixel_rate
            valid_rates = desc.get("pixelrates") or []
            if valid_rates and pixel_rate not in valid_rates:
                pixel_rate = max(valid_rates)

            min_exp_s = float(desc.get("min exposure time", 1e-4))
            max_exp_s = float(desc.get("max exposure time", 5.0))
            min_del_s = float(desc.get("min delay time", 0.0))
            max_del_s = float(desc.get("max delay time", 5.0))

            rate_hz = clamp_fps(target.target_fps if sync_mode == "independent" else global_fps)
            period_s = 1.0 / rate_hz
            daisy_master = bool(sync_mode == "daisy_chain" and is_chain_head)
            external = sync_mode != "independent" and not daisy_master
            target_trigger = "external exposure start & software trigger" if external else "auto sequence"

            original = self.actual_raw or self.device.configuration
            x, y, w, h = roi
            hw_roi = (x + 1, y + 1, x + w, y + h)
            binning_changed = tuple(original["binning"]) != (bx, by, bmode)
            trigger_changed = original.get("trigger") != target_trigger

            # Probe true sensor readout ceiling whenever geometry, pixel rate, shutter, or trigger changes.
            # Never trust readback()'s raw coc_runtime alone, because on pco.edge rolling shutter
            # PCO_GetCOCRuntime() returns pure overlapped readout (e.g. 31.40 ms on 5.5m @ 86 MHz)
            # without the ~0.55 ms non-overlapped external-trigger re-arm deadtime (31.95 ms base cycle).
            shutter_now = self.config.shutter_mode if self.actual_raw else _read_shutter_mode(self.device)
            wanted_ceiling_sig = (shutter_now, (bx, by, bmode), hw_roi, pixel_rate, target_trigger)
            need_ceiling_probe = (
                self._ceiling_sig != wanted_ceiling_sig
                or self._ceiling_fps is None
                or binning_changed
                or tuple(original["roi"]) != hw_roi
                or pixel_rate != original["pixel rate"]
                or trigger_changed
            )
            ceiling_fps = self._ceiling_fps
            if need_ceiling_probe:
                if binning_changed:
                    self.device.sdk.set_binning(bx, by, bmode)
                rate_changed = bool(pixel_rate and pixel_rate != original["pixel rate"])
                geom_patch = {
                    "roi": hw_roi,
                    "trigger": target_trigger,
                }
                if rate_changed:
                    geom_patch["pixel rate"] = pixel_rate
                if "noise filter" in original and target.noise_filter in ("off", "on", "on & hot pixel correction"):
                    if original["noise filter"] != target.noise_filter:
                        geom_patch["noise filter"] = target.noise_filter
                self.device.configuration = geom_patch
                self._trigger_cached = target_trigger
                if rate_changed:
                    desc = self.device.description
                    min_exp_s = float(desc.get("min exposure time", 1e-4))
                    max_exp_s = float(desc.get("max exposure time", 5.0))
                    min_del_s = float(desc.get("min delay time", 0.0))
                    max_del_s = float(desc.get("max delay time", 5.0))
                probe_min_s = min(max(min_exp_s, 1e-4), max_exp_s)
                _set_delay_exposure_seconds(
                    self.device,
                    delay_s=0.0,
                    exposure_s=probe_min_s,
                    desc=desc,
                    arm=True,
                )
                try:
                    min_coc_s = float(self.device.sdk.get_coc_runtime().get("coc runtime", 0.0))
                    pure_readout_s = (
                        min_coc_s
                        if shutter_now == "rolling shutter"
                        else max(0.001, min_coc_s - probe_min_s)
                    )
                    # Keep external-equivalent ceiling awareness even on daisy_master so UI & exposure stay consistent
                    ext_equiv = external or daisy_master
                    base_cycle_s = max(0.001, pure_readout_s + (0.00055 if ext_equiv else 0.0))
                    ceiling_fps = 1.0 / base_cycle_s
                    self._ceiling_sig = wanted_ceiling_sig
                    self._ceiling_fps = ceiling_fps
                except Exception:
                    pass
                original = self.device.configuration

            readout_s = (1.0 / ceiling_fps) if (ceiling_fps and ceiling_fps > 0) else 0.025
            probed_cfg = replace(target, estimated_fps=ceiling_fps, capabilities=desc)

            if target.auto_exposure:
                own_limit_s = compute_single_auto_exposure_s(
                    probed_cfg, sync_mode, global_fps, is_chain_head=is_chain_head
                )
                if sync_mode != "independent" and shared_auto_exp_s is not None:
                    wanted_s = min(own_limit_s, float(shared_auto_exp_s))
                    probe_exp_s = min(max(wanted_s, min_exp_s), max_exp_s)
                else:
                    probe_exp_s = own_limit_s
                probe_del_s = 0.0
            else:
                probe_exp_s = min(max(float(target.exposure_ms) / 1000.0, min_exp_s), max_exp_s)
                if daisy_master:
                    probe_exp_s = min(probe_exp_s, max(min_exp_s, period_s - 0.002))
                    probe_del_s = 0.0
                else:
                    probe_del_s = min(max(float(target.delay_ms) / 1000.0, min_del_s), max_del_s)

            patch = {}
            if binning_changed and not need_ceiling_probe:
                self.device.sdk.set_binning(bx, by, bmode)
                patch["roi"] = hw_roi
            elif tuple(original["roi"]) != hw_roi:
                patch["roi"] = hw_roi
            if original.get("trigger") != target_trigger:
                patch["trigger"] = target_trigger
            if pixel_rate and pixel_rate != original["pixel rate"]:
                patch["pixel rate"] = pixel_rate
            if "noise filter" in original and target.noise_filter in ("off", "on", "on & hot pixel correction"):
                if original["noise filter"] != target.noise_filter:
                    patch["noise filter"] = target.noise_filter

            if patch:
                self.device.configuration = patch
                self._trigger_cached = target_trigger

            exp_changed = abs(probe_exp_s - original["exposure time"]) > 1e-6
            del_changed = abs(probe_del_s - original["delay time"]) > 1e-6
            if exp_changed or del_changed:
                _set_delay_exposure_seconds(
                    self.device,
                    delay_s=probe_del_s if del_changed else None,
                    exposure_s=probe_exp_s if exp_changed else None,
                    desc=desc,
                    arm=True,
                )

            if target.auto_exposure or daisy_master:
                try:
                    coc_s = float(self.device.sdk.get_coc_runtime().get("coc runtime", 0.0))
                except Exception:
                    coc_s = 0.0
                if target.auto_exposure:
                    if sync_mode == "software":
                        guard_check_s = 0.0105 if (period_s - readout_s) > (min_exp_s + 0.0105) else 0.00105
                    elif external:
                        guard_check_s = 0.00105
                    else:
                        guard_check_s = 0.0015
                    safe_period_s = max(min_exp_s, period_s - guard_check_s)
                    busy_s = max(coc_s, (readout_s + probe_exp_s) if external else coc_s)
                    if busy_s > safe_period_s and probe_exp_s > min_exp_s:
                        trimmed_s = max(min_exp_s, probe_exp_s - (busy_s - safe_period_s))
                        if abs(trimmed_s - probe_exp_s) > 1e-5:
                            _set_delay_exposure_seconds(
                                self.device,
                                delay_s=0.0,
                                exposure_s=trimmed_s,
                                desc=desc,
                                arm=True,
                            )
                            try:
                                coc_s = float(self.device.sdk.get_coc_runtime().get("coc runtime", 0.0))
                            except Exception:
                                pass
                # Pace internal-clock cameras (Independent or Daisy Chain FPGA Master) via exact hardware delay
                if not external and coc_s > 0 and period_s > coc_s + 1e-6:
                    auto_del_s = min(max(period_s - coc_s, min_del_s), max_del_s)
                    try:
                        _set_delay_exposure_seconds(
                            self.device,
                            delay_s=auto_del_s,
                            desc=desc,
                            arm=True,
                        )
                    except Exception as exc:
                        if not _is_sdk_wrong_param(exc):
                            raise
                        DIAG.warn(
                            "camera",
                            f"{target.view_name or self.serial} ({self.model}:{self.serial}) rejected pacing delay "
                            f"{auto_del_s * 1000.0:.3f} ms; keeping delay=0",
                            sync=sync_mode,
                            fps=rate_hz,
                            shutter=shutter_now,
                            coc_ms=round(coc_s * 1000.0, 3),
                        )

            self.config = replace(
                target,
                serial=self.serial,
                model=self.model,
                target_fps=clamp_fps(target.target_fps),
                roi=roi,
                pixel_rate=pixel_rate,
            )
            self._init_static_acquisition_flags()
            out = self.readback(intrinsic_ceiling_fps=ceiling_fps)
            self._applied_sig = _config_signature(
                out,
                sync_mode,
                global_fps,
                is_chain_head=is_chain_head,
                shared_auto_exp_s=shared_auto_exp_s,
            )
            DIAG.debug(
                "camera",
                f"Configured {out.view_name} ({self.serial})",
                sync=sync_mode,
                daisy_master=daisy_master,
                fps=rate_hz,
                roi=out.roi,
                binning=out.binning,
                exp_ms=round(out.effective_exposure_ms, 3),
                delay_ms=round(out.effective_delay_ms, 3),
                ceiling_fps=round(out.estimated_fps or 0.0, 2),
                bits=out.bits,
            )
            return out

    def _set_hwio_cached(self, *, trig_in: bool, expos_out: bool) -> None:
        shutter = self.config.shutter_mode or "rolling shutter"
        sig = (bool(trig_in), bool(expos_out), shutter)
        if self._hwio_sig == sig:
            return
        try:
            self.device.configureHWIO_1_exposureTrigger(bool(trig_in), "rising edge")
        except Exception:
            pass
        try:
            timing = "first line" if (expos_out and shutter == "rolling shutter") else None
            try:
                self.device.configureHWIO_4_statusExpos(bool(expos_out), "high level", "status expos", timing)
            except Exception:
                self.device.configureHWIO_4_statusExpos(bool(expos_out), "high level", "status expos", None)
        except Exception:
            pass
        self._hwio_sig = sig

    def prepare_for_session(
        self,
        sync_mode: str,
        *,
        preview: bool,
        global_fps: int = DEFAULT_FPS,
        is_chain_head: bool = False,
        is_chain_sender: bool = False,
        sync_clock: bool = True,
        shared_auto_exp_s: float | None = None,
    ) -> CameraConfig:
        with _SDK_CONFIG_LOCK:
            wanted_sig = _config_signature(
                self.config,
                sync_mode,
                global_fps,
                is_chain_head=is_chain_head,
                shared_auto_exp_s=shared_auto_exp_s,
            )
            if self._applied_sig != wanted_sig:
                self.apply_config(
                    self.config,
                    sync_mode=sync_mode,
                    global_fps=global_fps,
                    is_chain_head=is_chain_head,
                    shared_auto_exp_s=shared_auto_exp_s,
                )

            with self._lock:
                self._stop_if_needed()
                self._init_static_acquisition_flags()

                daisy_master = bool(sync_mode == "daisy_chain" and is_chain_head)
                external = sync_mode != "independent" and not daisy_master
                target_trigger = "external exposure start & software trigger" if external else "auto sequence"
                if self._trigger_cached != target_trigger:
                    self.device.configuration = {"trigger": target_trigger}
                    self._trigger_cached = target_trigger
                    if self.actual_raw:
                        self.actual_raw["trigger"] = target_trigger

                if sync_mode == "daisy_chain":
                    self._set_hwio_cached(trig_in=not is_chain_head, expos_out=is_chain_sender)
                elif sync_mode == "pico":
                    self._set_hwio_cached(trig_in=True, expos_out=False)
                else:
                    self._set_hwio_cached(trig_in=False, expos_out=False)

                if sync_clock and not self._clock_synced:
                    now = datetime.now(timezone.utc)
                    try:
                        self.device.sdk.set_date_time(
                            now.year, now.month, now.day, now.hour, now.minute, now.second
                        )
                        self._clock_synced = True
                    except Exception:
                        pass

                self.preview_mode = bool(preview)
                return self.config

    def configure_for_chain_probe(self, *, expos_out: bool = True) -> None:
        with _SDK_CONFIG_LOCK, self._lock:
            _ensure_stopped(self.device)
            self._streaming = False
            self._init_static_acquisition_flags()
            if self._trigger_cached != "external exposure start & software trigger":
                self.device.configuration = {"trigger": "external exposure start & software trigger"}
                self._trigger_cached = "external exposure start & software trigger"
            _set_delay_exposure_seconds(self.device, delay_s=0.0, arm=False)
            self._applied_sig = None
            self.config = replace(self.config, effective_delay_ms=0.0)
            self._set_hwio_cached(trig_in=True, expos_out=bool(expos_out))
            self.last_image_count = 0
            self.device.record(number_of_images=4, mode="ring buffer")
            self._streaming = True

    def start_stream(self, preview: bool) -> None:
        with self._lock:
            self.preview_mode = bool(preview)
            self.last_image_count = 0
            self._preview_recoveries = 0
            self._halted = False
            if preview:
                self._fifo_stream = False
                self.device.record(number_of_images=4, mode="ring buffer")
            else:
                fifo_ok = False
                last_exc = None
                for depth in (128, 64, 32, 16):
                    try:
                        self._fifo_stream = True
                        self.device.record(number_of_images=depth, mode="fifo")
                        fifo_ok = True
                        DIAG.debug(
                            "camera",
                            f"Started FIFO stream on {self.config.view_name} ({self.serial})",
                            fifo_frames=depth,
                        )
                        break
                    except Exception as exc:
                        last_exc = exc
                        if "80153004" in str(exc).lower():
                            break
                        _ensure_stopped(self.device)
                if not fifo_ok:
                    if last_exc is not None and "80153004" not in str(last_exc).lower():
                        self._fifo_stream = False
                        raise last_exc
                    self._fifo_stream = False
                    self.device.record(number_of_images=64, mode="ring buffer")
            self._streaming = True

    def halt_acquisition(self) -> None:
        """Stop sensor exposure/trigger output immediately while leaving buffered FIFO frames readable."""
        with self._lock:
            self._halted = True
            try:
                if getattr(self.device, "rec", None) is not None and getattr(self.device.rec, "recorder_handle", None) is not None:
                    if self.device.rec.recorder_handle.value is not None:
                        self.device.rec.stop_record()
                        return
                self.device.stop()
            except Exception:
                try:
                    self.device.sdk.set_recording_state("off")
                except Exception:
                    pass

    def proc_count(self) -> int:
        return int(self.device.rec.get_status()["dwProcImgCount"])

    def force_trigger(self) -> bool:
        res = self.device.sdk.force_trigger()
        return res.get("triggered") == "successful"

    def read_frame(self, want_image: bool = True) -> tuple[int, Frame | None]:
        if not self._streaming:
            time.sleep(0.002)
            return 0, None

        # Yield USB / PCO DLL lock right around a scheduled software trigger beat so force_trigger()
        # never queues behind a 2 MiB PCO_RecorderCopyImage call (16-frame RAM FIFO holds frames safely).
        beat_ns = self.next_beat_ns
        if beat_ns and self._fifo_stream:
            rem_ns = beat_ns - time.perf_counter_ns()
            if -400_000 <= rem_ns <= 2_600_000:
                time.sleep(0.001)
                return 0, None

        status = self.device.rec.get_status()
        if status["dwLastError"]:
            err = status["dwLastError"]
            if self.preview_mode and (err & 0xFFFF) == 0x2005 and self._preview_recoveries < 3:
                self._preview_recoveries += 1
                _ensure_stopped(self.device)
                time.sleep(0.05)
                self.last_image_count = 0
                self.device.record(number_of_images=4, mode="ring buffer")
                self._streaming = True
                return 0, None
            raise RuntimeError(f"{self.config.view_name} ({self.serial}): {self.device.sdk.get_error_text(err)}")

        if not self.preview_mode and self._fifo_stream and status.get("bFIFOOverflow"):
            raise RuntimeError(f"{self.config.view_name} ({self.serial}): camera FIFO overflow")

        count = int(status["dwProcImgCount"])
        if not count or (not self._fifo_stream and count == self.last_image_count):
            if not status["bIsRunning"]:
                if self._halted:
                    time.sleep(0.003)
                    return 0, None
                raise RuntimeError(f"{self.config.view_name} ({self.serial}): camera stopped")
            time.sleep(0.004 if self.preview_mode else 0.0015)
            return 0, None

        self._preview_recoveries = 0
        if not self._fifo_stream:
            delta = max(1, count - self.last_image_count)
            self.last_image_count = count
            if self.preview_mode and not want_image:
                return delta, None
            pixels, meta = self.device.image(0xFFFFFFFF, data_format="Mono16")
            delta = 1 if not self.preview_mode else delta
        else:
            delta = 1
            self.last_image_count = count
            pixels, meta = self.device.image(0, data_format="Mono16")

        received_ns = time.monotonic_ns()
        stamp = (meta or {}).get("timestamp bcd") or (meta or {}).get("timestamp")
        hw_ns, frame_id = -1, count
        if stamp and stamp.get("month") and stamp.get("day"):
            minute = timegm(
                (stamp["year"], stamp["month"], stamp["day"], stamp["hour"], stamp["minute"], 0)
            )
            hw_ns = minute * 10**9 + round(stamp["second"] * 10**6) * 1000
            frame_id = int(stamp.get("image counter", count))
        return delta, Frame(pixels, hw_ns, received_ns, frame_id)

    def stop_stream(self) -> None:
        with _SDK_CONFIG_LOCK, self._lock:
            _ensure_stopped(self.device)
            self._streaming = False
            self._halted = False

    def close(self) -> None:
        with _SDK_CONFIG_LOCK, self._lock:
            _ensure_stopped(self.device)
            self._streaming = False
            try:
                self.device.close()
            except Exception:
                pass


class CameraPool:
    """Manage open camera handles for N PCO.edge 4.2/5.5 cameras with parallel configuration."""

    def __init__(self, scanner=None):
        self.handles: dict[str, PcoCameraHandle] = {}
        self._scanner = scanner

    def scan(
        self,
        profile=None,
        *,
        sync_mode: str | None = None,
        configure_new: bool = True,
    ) -> list[CameraConfig]:
        fps = profile.sync.fps if profile else DEFAULT_FPS
        eff_mode = sync_mode or (profile.sync.mode if profile else "daisy_chain")
        with _SDK_CONFIG_LOCK:
            if self._scanner is not None:
                fresh_handles = self._scanner(self.handles)
                self.handles = {h.serial: h for h in fresh_handles}
            else:
                from pco.camera_exception import CameraException

                alive = {}
                for serial, handle in list(self.handles.items()):
                    if handle.is_alive():
                        alive[serial] = handle
                    else:
                        handle.close()
                self.handles = alive

                while True:
                    try:
                        dev = _open_usb_camera(None)
                    except CameraException as exc:
                        if "no camera found" in str(exc).lower():
                            break
                        raise
                    serial = str(dev.camera_serial)
                    if serial in self.handles:
                        dev.close()
                        break
                    handle = PcoCameraHandle(dev)
                    if profile and serial in profile.cameras:
                        handle.readback()
                    elif configure_new:
                        try:
                            handle.apply_initial_preset(fps=fps)
                        except Exception:
                            handle.readback()
                    else:
                        try:
                            handle.prepare_default_preset(fps=fps)
                        except Exception:
                            handle.readback()
                    self.handles[serial] = handle

            ordered = sorted(self.handles.values(), key=lambda h: h.serial)
            configs = []
            for idx, handle in enumerate(ordered, start=1):
                cfg = handle.config if handle.actual_raw else handle.readback()
                if profile is not None:
                    merged = profile.apply_to_camera(cfg, idx)
                    handle.config = merged
                    cfg = merged
                elif not cfg.view_name:
                    cfg = replace(cfg, view_name=f"cam{idx}", chain_order=cfg.chain_order or idx)
                    handle.config = cfg
                configs.append(cfg)

            configs = normalize_camera_order_and_names(configs, sync_mode=eff_mode)
            for cfg in configs:
                self.handles[cfg.serial].config = cfg
            return configs

    def apply_configs(
        self,
        configs: list[CameraConfig],
        sync_mode: str = "daisy_chain",
        global_fps: int = DEFAULT_FPS,
        *,
        skip_failed: bool = False,
    ) -> list[CameraConfig]:
        if not configs:
            return []

        with _SDK_CONFIG_LOCK:
            merged_view = {ser: h.config for ser, h in self.handles.items()}
            for cfg in configs:
                merged_view[cfg.serial] = cfg
            active_sorted = sorted(
                (c for c in merged_view.values() if c.active),
                key=lambda c: (c.chain_order if c.chain_order > 0 else 9999, c.serial),
            )
            head_serial = active_sorted[0].serial if active_sorted else None
            shared_exp_s = compute_shared_auto_exposure_s(list(merged_view.values()), sync_mode, global_fps)

            def _apply_one(cfg: CameraConfig, shared_s: float | None) -> CameraConfig:
                handle = self.handles.get(cfg.serial)
                if handle is None:
                    raise RuntimeError(f"Camera {cfg.serial} disconnected; scan again")
                try:
                    return handle.apply_config(
                        cfg,
                        sync_mode=sync_mode,
                        global_fps=global_fps,
                        is_chain_head=(sync_mode == "daisy_chain" and cfg.serial == head_serial),
                        shared_auto_exp_s=shared_s,
                    )
                except Exception as exc:
                    DIAG.error(
                        "camera",
                        f"apply_config failed on {cfg.view_name or cfg.serial} ({handle.model}:{cfg.serial}): {exc}",
                        sync=sync_mode,
                        fps=global_fps,
                        head=(sync_mode == "daisy_chain" and cfg.serial == head_serial),
                        roi=cfg.roi,
                        binning=cfg.binning,
                        pixel_rate=cfg.pixel_rate,
                        shutter=cfg.shutter_mode,
                    )
                    raise

            results: dict[str, CameraConfig] = {}
            failed: list[tuple[CameraConfig, Exception]] = []
            for c in configs:
                try:
                    results[c.serial] = _apply_one(c, shared_exp_s)
                except Exception as exc:
                    if not skip_failed:
                        raise
                    failed.append((c, exc))
                    bad_handle = self.handles.pop(c.serial, None)
                    merged_view.pop(c.serial, None)
                    if bad_handle is not None:
                        try:
                            bad_handle.close()
                        except Exception:
                            pass
                    DIAG.warn(
                        "scan",
                        f"Skipped unresponsive camera {c.view_name or c.serial} ({c.serial}): {exc}",
                        serial=c.serial,
                    )

            if failed and not results:
                raise failed[-1][1]

            # If a geometry/rate change shifted the rig-wide readout bottleneck, sync all active auto-exposure peers
            for ser, updated in results.items():
                merged_view[ser] = updated
            new_shared_s = compute_shared_auto_exposure_s(list(merged_view.values()), sync_mode, global_fps)
            if new_shared_s is not None and sync_mode != "independent":
                shared_shifted = shared_exp_s is None or abs(new_shared_s - shared_exp_s) > 2e-5
                need_realign = [
                    c
                    for c in merged_view.values()
                    if c.active
                    and c.auto_exposure
                    and c.serial in self.handles
                    and (
                        (shared_shifted and abs(c.effective_exposure_ms - new_shared_s * 1000.0) > 0.035)
                        or (c.serial not in results and abs(c.effective_exposure_ms - new_shared_s * 1000.0) > 0.035)
                    )
                ]
                for c in need_realign:
                    try:
                        results[c.serial] = _apply_one(c, new_shared_s)
                    except Exception:
                        if not skip_failed:
                            raise

            ordered_serials = [c.serial for c in configs if c.serial in results]
            for ser in results:
                if ser not in ordered_serials:
                    ordered_serials.append(ser)
            return [results[ser] for ser in ordered_serials]

    def get_handles(self, configs: list[CameraConfig]) -> list[PcoCameraHandle]:
        out = []
        for cfg in configs:
            h = self.handles.get(cfg.serial)
            if h is None:
                raise RuntimeError(f"Camera {cfg.view_name} ({cfg.serial}) disconnected")
            h.config = cfg
            out.append(h)
        return out

    def close_all(self) -> None:
        for handle in list(self.handles.values()):
            handle.close()
        self.handles.clear()
