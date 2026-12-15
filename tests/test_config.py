from pathlib import Path
import tempfile
import unittest

import numpy as np

from multicam_record.cli import build_parser
from multicam_record.config import (
    RigProfile,
    load_rig_profile,
    save_rig_profile,
    workspace_logs_dir,
    workspace_snapshots_dir,
)
from multicam_record.engine import build_session_path
from multicam_record.processing import display_gray8, process_frame, sample_histogram
from multicam_record.schema import (
    CameraConfig,
    RecordingSettings,
    SyncSettings,
    centered_roi,
    ensure_unique_view_names,
    normalize_camera_order_and_names,
    validate_hardware_roi,
)


class ConfigAndProcessingTests(unittest.TestCase):
    def test_roi_geometry_and_validation(self):
        desc = {
            "max width": 2560,
            "max height": 2160,
            "min width": 64,
            "min height": 16,
            "roi steps": (4, 1),
            "roi is horz symmetric": False,
            "roi is vert symmetric": True,
            "binning horz vec": [1, 2, 4],
            "binning vert vec": [1, 2, 4],
            "has average binning": False,
        }
        roi = centered_roi(2560, 2160, (2, 2, "sum"), "1024x1024", desc)
        self.assertEqual(roi, (128, 28, 1024, 1024))
        validate_hardware_roi(roi, (2, 2, "sum"), desc, lock_vertical_symmetry=True)
        with self.assertRaises(ValueError):
            validate_hardware_roi((128, 10, 1024, 1024), (2, 2, "sum"), desc, lock_vertical_symmetry=True)

    def test_rig_profile_roundtrip_and_workspace_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "workspace"
            rig_file = Path(tmp) / "rig.toml"
            cams = ensure_unique_view_names(
                [
                    CameraConfig(serial="101", model="pco.edge 4.2m LT", view_name="cam", black=120, white=4500, gamma=0.6),
                    CameraConfig(serial="102", model="pco.edge 5.5m USB", view_name="cam", black=300, white=9000, gamma=1.8),
                ]
            )
            self.assertEqual([c.view_name for c in cams], ["cam", "cam_2"])

            prof = RigProfile(
                sync=SyncSettings(mode="daisy_chain", fps=30, marker_enabled=True, marker_pulse_us=8000),
                recording=RecordingSettings(
                    folder=str(ws),
                    snapshot_folder=str(workspace_snapshots_dir(ws)),
                    prefix="exp",
                ),
                debug_mode=True,
                auto_levels_on_live=False,
            )
            prof.update_from_cameras(cams)
            save_rig_profile(prof, rig_file)

            reloaded = load_rig_profile(rig_file)
            self.assertEqual(reloaded.sync.mode, "daisy_chain")
            self.assertTrue(reloaded.sync.marker_enabled)
            self.assertEqual(reloaded.sync.marker_pulse_us, 8000)
            self.assertEqual(reloaded.recording.folder, str(ws))
            self.assertEqual(workspace_logs_dir(reloaded.recording.folder), ws / "logs")
            self.assertTrue(reloaded.debug_mode)
            self.assertFalse(reloaded.auto_levels_on_live)
            applied = reloaded.apply_to_camera(CameraConfig(serial="102"), 2)
            self.assertEqual(applied.view_name, "cam_2")
            # Display levels (black, white, gamma) are intentionally not persisted in rig.toml
            self.assertEqual(applied.black, 0)
            self.assertEqual(applied.white, 65535)
            self.assertEqual(applied.gamma, 1.0)

            # External (Pico) GP1-GP5 sorting & clean camX naming (no cam1_2 / cam2_2 suffixes)
            messy = [
                CameraConfig(serial="61002364", view_name="cam2_2", gpio_slot=4),
                CameraConfig(serial="61001654", view_name="cam2", gpio_slot=1),
                CameraConfig(serial="61006017", view_name="cam1_2", gpio_slot=5),
                CameraConfig(serial="61000888", view_name="cam1", gpio_slot=2),
                CameraConfig(serial="61007943", view_name="top", gpio_slot=3),
            ]
            norm = normalize_camera_order_and_names(messy, sync_mode="pico")
            self.assertEqual([c.gpio_slot for c in norm], [1, 2, 3, 4, 5])
            self.assertEqual([c.view_name for c in norm], ["cam1", "cam2", "top", "cam4", "cam5"])

    def test_pixel_processing_and_histogram(self):
        raw = np.array([[0, 1000, 2000]], dtype=np.uint16)
        mapped = display_gray8(raw, 0, 2000)
        self.assertEqual(mapped[0].tolist(), [0, 128, 255])
        self.assertEqual(display_gray8(raw, 0, 2000, gamma=0.5)[0].tolist(), [0, 180, 255])
        self.assertEqual(display_gray8(raw, 0, 2000, gamma=2.0)[0].tolist(), [0, 64, 255])

        cfg8 = CameraConfig(serial="1", bits=8, black=0, white=2000, gamma=0.5)
        out8 = process_frame(raw, cfg8)
        self.assertEqual(out8.dtype, np.uint8)
        self.assertEqual(out8[0].tolist(), [0, 180, 255])

        cfg16 = CameraConfig(serial="1", bits=16, black=0, white=2000, gamma=0.5)
        self.assertTrue(np.array_equal(process_frame(raw, cfg16), raw))

        stats = sample_histogram(np.arange(1024, dtype=np.uint16).reshape(32, 32))
        self.assertEqual(int(stats["counts"].sum()), 1024)
        self.assertLess(stats["auto_black"], stats["auto_white"])

    def test_cli_subcommands(self):
        parser = build_parser()
        rec_args = parser.parse_args(["recorder", "--debug"])
        self.assertEqual(rec_args.command, "recorder")
        self.assertTrue(rec_args.debug)

        ins_args = parser.parse_args(["inspector", "demo.zarr"])
        self.assertEqual(ins_args.command, "inspector")
        self.assertEqual(ins_args.session, "demo.zarr")

        ana_args = parser.parse_args(["analyze", "demo.zarr"])
        self.assertEqual(ana_args.command, "analyze")
        self.assertEqual(ana_args.session, "demo.zarr")

        prefixed = build_session_path(Path("D:/data"), "mouse01")
        self.assertTrue(prefixed.name.startswith("mouse01_"))
        self.assertTrue(prefixed.name.endswith(".zarr"))


if __name__ == "__main__":
    unittest.main()
