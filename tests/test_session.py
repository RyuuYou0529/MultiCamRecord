from pathlib import Path
import tempfile
import unittest

import av
import numpy as np

from multicam_record.analyze import analyze_session
from multicam_record.schema import CameraConfig, Frame
from multicam_record.session import Inspector, SessionReader, SessionWriter


class SessionIOTests(unittest.TestCase):
    def test_zarr_sharded_schema_alignment_mp4_and_analyze(self):
        with tempfile.TemporaryDirectory() as tmp:
            zarr_path = Path(tmp) / "trial_20261207_110000.zarr"
            c1 = CameraConfig(serial="1", view_name="cam1", roi=(0, 0, 64, 48), bits=16, gamma=0.65, chain_order=1)
            c2 = CameraConfig(serial="2", view_name="cam2", roi=(0, 0, 64, 48), bits=8, gamma=1.25, chain_order=2)

            writer = SessionWriter(
                zarr_path,
                [c1, c2],
                sync_mode="daisy_chain",
                target_fps=30,
                planned_count=10,
                period_us=33_333,
                compression=True,
                prefix="trial",
            )
            t0 = 1_700_000_000_000_000_000
            dt = 33_333_333
            frames_1 = [
                Frame(np.full((48, 64), i * 2000, dtype=np.uint16), t0 + i * dt, 1000 + i * dt, i, i)
                for i in range(1, 5)
            ]
            # Simulate a dropped pulse #2 on cam2
            frames_2 = [
                Frame(np.full((48, 64), i * 40, dtype=np.uint8), t0 + i * dt + 8_000, 1000 + i * dt, idx, i)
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

            # Verify sharding, chunks, exact truncated shapes, and int32/int64 dtypes
            f_arr = reader.cameras["cam1"]["frames"]
            self.assertEqual(f_arr.shape, (4, 48, 64))
            self.assertEqual(f_arr.shards, (128, 48, 64))
            self.assertEqual(f_arr.chunks, (4, 48, 64))
            self.assertEqual(reader.cameras["cam1"]["hardware_time_ns"].dtype, np.dtype("int64"))
            self.assertEqual(reader.cameras["cam1"]["host_monotonic_ns"].dtype, np.dtype("int64"))
            self.assertEqual(reader.cameras["cam1"]["camera_frame_id"].dtype, np.dtype("int32"))
            self.assertEqual(reader.cameras["cam1"]["trigger_id"].dtype, np.dtype("int32"))

            inspector = Inspector(zarr_path)
            self.assertTrue(inspector.verified)
            self.assertAlmostEqual(inspector.levels["cam1"][2], 0.65, places=2)
            self.assertEqual(inspector.length, 4)
            self.assertIsNotNone(inspector.image("cam1", 1))
            self.assertIsNone(inspector.image("cam2", 1))

            mp4_path = Path(tmp) / "out.mp4"
            inspector.export(mp4_path, ["cam1", "cam2"], 0, 3)
            with av.open(mp4_path) as container:
                decoded = sum(1 for _ in container.decode(video=0))
            self.assertEqual(decoded, 4)

            # Verify offline 3D consistency analyzer writes & overwrites inside <session.zarr>/
            report, summary_txt, json_out, png_out = analyze_session(zarr_path)
            self.assertEqual(json_out, zarr_path / "analysis.json")
            self.assertEqual(png_out, zarr_path / "analysis.png")
            self.assertTrue(json_out.exists() and png_out.exists() and png_out.stat().st_size > 1000)
            self.assertEqual(report["verdict"], "FAIL")  # 3/4 = 75% < 95% threshold
            self.assertFalse(report["overview"]["direct_index_safe"])
            self.assertEqual(report["drops_and_yield"]["per_camera"]["cam2"]["untriggered_or_busy_drops"], 1)
            self.assertIn("MultiCam 3D Reconstruction Audit", summary_txt)

            # Second run overwrites cleanly
            analyze_session(zarr_path)
            reader.close()
            inspector.session.close()

    def test_reader_chunk_cache_batch_and_prefetch(self):
        with tempfile.TemporaryDirectory() as tmp:
            zarr_path = Path(tmp) / "cache_test.zarr"
            cfgs = [
                CameraConfig(serial="1", view_name="cam1", roi=(0, 0, 64, 48), bits=8),
                CameraConfig(serial="2", view_name="cam2", roi=(0, 0, 64, 48), bits=8),
            ]
            writer = SessionWriter(zarr_path, cfgs, sync_mode="pico", target_fps=24, planned_count=8)
            for name in ("cam1", "cam2"):
                batch = [
                    Frame(np.full((48, 64), (i + 1) * 10, dtype=np.uint8), i * 1000, i * 1000, i + 1, i + 1)
                    for i in range(8)
                ]
                writer.append(name, batch)
            writer.finish("complete", "", pulses_sent=8)

            ins = Inspector(zarr_path)
            try:
                self.assertEqual(list(ins.frame_ids["cam1"]), list(range(1, 9)))
                # Wrap underlying Zarr array to count actual chunk reads
                reads = {"cam1": 0, "cam2": 0}
                for name in ("cam1", "cam2"):
                    orig = ins.session._frame_arrays[name]

                    class _CountingArray:
                        def __init__(self, arr, key):
                            self._arr = arr
                            self._key = key

                        def __getitem__(self, item):
                            reads[self._key] += 1
                            return self._arr[item]

                    ins.session._frame_arrays[name] = _CountingArray(orig, name)

                # Reading all 4 frames of chunk 0 via frames_batch must only hit Zarr ONCE per camera
                for idx in range(4):
                    out = ins.session.frames_batch([("cam1", idx), ("cam2", idx)])
                    self.assertEqual(int(out["cam1"][0, 0]), (idx + 1) * 10)
                    self.assertEqual(int(out["cam2"][0, 0]), (idx + 1) * 10)
                self.assertEqual(reads, {"cam1": 1, "cam2": 1})

                # Prefetch chunk 1 in background and verify subsequent read hits cache (total reads = 2)
                ins.session.prefetch([("cam1", 4), ("cam2", 4)])
                for idx in range(4, 8):
                    out = ins.session.frames_batch([("cam1", idx), ("cam2", idx)])
                    self.assertEqual(int(out["cam1"][0, 0]), (idx + 1) * 10)
                self.assertEqual(reads, {"cam1": 2, "cam2": 2})
            finally:
                ins.session.close()


if __name__ == "__main__":
    unittest.main()
