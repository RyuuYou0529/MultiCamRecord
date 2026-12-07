from pathlib import Path
import tempfile
import unittest

import numpy as np

from multicam_record.config import (
    RigProfile,
    load_rig_profile,
    save_rig_profile,
    workspace_logs_dir,
    workspace_snapshots_dir,
)
from multicam_record.processing import display_gray8, process_frame, sample_histogram
from multicam_record.schema import (
    CameraConfig,
    RecordingSettings,
    SyncSettings,
    centered_roi,
    ensure_unique_view_names,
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
                    CameraConfig(serial="101", model="pco.edge 4.2m LT", view_name="cam"),
                    CameraConfig(serial="102", model="pco.edge 5.5m USB", view_name="cam"),
                ]
            )
            self.assertEqual([c.view_name for c in cams], ["cam", "cam_2"])

            prof = RigProfile(
                sync=SyncSettings(mode="daisy_chain", fps=30),
                recording=RecordingSettings(
                    folder=str(ws),
                    snapshot_folder=str(workspace_snapshots_dir(ws)),
                    prefix="exp",
                ),
                debug_mode=True,
            )
            prof.update_from_cameras(cams)
            save_rig_profile(prof, rig_file)

            reloaded = load_rig_profile(rig_file)
            self.assertEqual(reloaded.sync.mode, "daisy_chain")
            self.assertEqual(reloaded.recording.folder, str(ws))
            self.assertEqual(workspace_logs_dir(reloaded.recording.folder), ws / "logs")
            self.assertTrue(reloaded.debug_mode)
            applied = reloaded.apply_to_camera(CameraConfig(serial="102"), 2)
            self.assertEqual(applied.view_name, "cam_2")

    def test_pixel_processing_and_histogram(self):
        raw = np.array([[0, 1000, 2000]], dtype=np.uint16)
        mapped = display_gray8(raw, 0, 2000)
        self.assertEqual(mapped[0].tolist(), [0, 128, 255])

        cfg8 = CameraConfig(serial="1", bits=8, black=0, white=2000)
        self.assertEqual(process_frame(raw, cfg8).dtype, np.uint8)

        stats = sample_histogram(np.arange(1024, dtype=np.uint16).reshape(32, 32))
        self.assertEqual(int(stats["counts"].sum()), 1024)
        self.assertLess(stats["auto_black"], stats["auto_white"])


if __name__ == "__main__":
    unittest.main()
