from pathlib import Path
import tempfile
import unittest

import av
import numpy as np

from multicam_record.schema import CameraConfig, Frame
from multicam_record.session import Inspector, SessionReader, SessionWriter


class SessionIOTests(unittest.TestCase):
    def test_zarr_session_alignment_and_mp4_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            zarr_path = Path(tmp) / "sample.zarr"
            c1 = CameraConfig(serial="1", view_name="cam1", roi=(0, 0, 64, 48), bits=16, chain_order=1)
            c2 = CameraConfig(serial="2", view_name="cam2", roi=(0, 0, 64, 48), bits=8, chain_order=2)

            writer = SessionWriter(
                zarr_path,
                [c1, c2],
                sync_mode="daisy_chain",
                target_fps=30,
                planned_count=4,
                period_us=33_333,
                compression=True,
            )
            t0 = 1_700_000_000_000_000_000
            dt = 33_333_000
            frames_1 = [
                Frame(np.full((48, 64), i * 2000, dtype=np.uint16), t0 + i * dt, 1000 + i * dt, i, i)
                for i in range(1, 5)
            ]
            # Simulate a dropped pulse #2 on cam2
            frames_2 = [
                Frame(np.full((48, 64), i * 40, dtype=np.uint8), t0 + i * dt, 1000 + i * dt, idx, i)
                for idx, i in enumerate((1, 3, 4), start=1)
            ]
            writer.append("cam1", frames_1)
            writer.append("cam2", frames_2)
            writer.finish(
                "complete",
                "",
                pulses_sent=4,
                received={"cam1": 4, "cam2": 3},
                dropped={"cam1": 0, "cam2": 1},
            )

            reader = SessionReader(zarr_path)
            self.assertEqual(reader.names, ["cam1", "cam2"])
            self.assertEqual(reader.count("cam1"), 4)
            self.assertEqual(reader.count("cam2"), 3)

            inspector = Inspector(zarr_path)
            self.assertTrue(inspector.verified)
            self.assertEqual(inspector.length, 4)
            self.assertIsNotNone(inspector.image("cam1", 1))
            self.assertIsNone(inspector.image("cam2", 1))  # Missing pulse #2 aligns cleanly as None

            mp4_path = Path(tmp) / "out.mp4"
            inspector.export(mp4_path, ["cam1", "cam2"], 0, 3)
            with av.open(mp4_path) as container:
                decoded = sum(1 for _ in container.decode(video=0))
            self.assertEqual(decoded, 4)


if __name__ == "__main__":
    unittest.main()
