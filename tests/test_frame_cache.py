import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import frame_cache
import main
import web


def write_frames(folder, indices):
    for i in indices:
        assert cv2.imwrite(str(folder / (frame_cache.PATTERN % i)), np.full((16, 16, 3), i, dtype=np.uint8))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class FrameCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / ("1" * 32)
        self.cache.mkdir()
        self.output = self.root / "result.mp4"

    def audio(self, path):
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=1000",
                        "-t", "0.25", "-c:a", "aac", str(path)], check=True)

    def assert_video(self, path, count, fps, audio=False):
        probe = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)])
        import json
        streams = json.loads(probe)["streams"]
        video = next(row for row in streams if row["codec_type"] == "video")
        self.assertEqual(int(video["nb_frames"]), count)
        self.assertEqual(video["avg_frame_rate"], fps)
        self.assertEqual(any(row["codec_type"] == "audio" for row in streams), audio)

    def test_reencode_from_persistent_cache_by_web(self):
        write_frames(self.cache, range(6))
        self.audio(self.cache / frame_cache.AUDIO)
        frame_cache.save_manifest(self.cache, 6, 12, 0.1, True)
        client = web.app.test_client()
        try:
            with patch.object(web, "CACHE_DIR", self.root), patch.object(web, "main", side_effect=AssertionError("must not render")):
                self.assertEqual(client.get("/frame-caches").json["caches"][0]["key"], self.cache.name)
                export = f"/frame-caches/{self.cache.name}/export"
                self.assertEqual(client.post(export).status_code, 403)
                job = client.post(export, headers={"X-Studio": "local"})
                self.assertEqual(job.status_code, 200)
                self.assertTrue(web.busy.acquire(timeout=10))
                web.busy.release()
                key = job.json["key"]
                self.assertTrue(client.get(f"/jobs/{key}").json["ready"])
                with client.get(f"/jobs/{key}/result?download") as response:
                    self.assertIn("attachment", response.headers["Content-Disposition"])
                    self.output.write_bytes(response.data)
        finally:
            # An encode-only job must leave the saved cache intact.
            self.assertTrue((self.cache / frame_cache.MANIFEST).is_file())
        self.assert_video(self.output, 6, "12/1", audio=True)

    def test_failed_encode_keeps_new_cache(self):
        self.cache.rmdir()
        args = type("Args", (), dict(video=str(web.root / "examples/example_jpn.mp4"), out_dir=str(self.root),
                                      frame=0, num_frames=3, frame_cache=str(self.cache), output=str(self.output)))
        def render(args, timer, cap, folder):
            write_frames(Path(folder), range(3))
            (Path(folder) / "journey.json").write_text("{}")
            return {}, 24.0, None

        with patch.object(main, "_render_grid", side_effect=render), patch.object(main, "encode_cache", side_effect=RuntimeError("encoder failed")):
            with self.assertRaisesRegex(RuntimeError, "encoder failed"):
                main.run_grid_mode(args, main.Timer())
        self.assertTrue((self.cache / frame_cache.MANIFEST).is_file())
        frame_cache.encode_cache(self.cache, self.output)
        self.assert_video(self.output, 3, "24/1")

    def test_missing_frame_and_existing_output_are_rejected(self):
        write_frames(self.cache, range(4))
        frame_cache.save_manifest(self.cache, 4, 24, 0, False)
        (self.cache / "frame_00001.png").unlink()
        with self.assertRaisesRegex(ValueError, "frame_00001"):
            frame_cache.encode_cache(self.cache, self.output)
        self.assertFalse(self.output.exists())
        self.output.write_bytes(b"keep it")
        with self.assertRaisesRegex(ValueError, "new .mp4"):
            frame_cache.encode_cache(self.cache, self.output)
        self.assertEqual(self.output.read_bytes(), b"keep it")

    def test_legacy_sequence_uses_explicit_rate_and_number(self):
        write_frames(self.cache, range(12, 15))
        with self.assertRaisesRegex(ValueError, "--fps"):
            frame_cache.encode_cache(self.cache, self.output)
        frame_cache.encode_cache(self.cache, self.output, fps=20)
        self.assert_video(self.output, 3, "20/1")
