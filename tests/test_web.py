import io
import unittest
from pathlib import Path
from unittest.mock import patch

import web


class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = web.app.test_client()

    def submit(self, **options):
        fields = dict(country="VNM", mode="otsu", start="0", length="1", kind="image")
        fields.update(options)
        fields["video"] = (io.BytesIO((web.root / "examples/example_jpn.mp4").read_bytes()), "test.mp4")
        response = self.client.post("/jobs", data=fields, headers={"X-Studio": "local"})
        response.request.environ["wsgi.input"].close()
        return response

    def test_invalid_range_releases_worker(self):
        self.assertEqual(self.submit(start="-1").status_code, 400)
        self.assertEqual(self.submit(length="31").status_code, 400)
        self.assertFalse(web.busy.locked())

    def test_local_requests_only(self):
        self.assertEqual(self.client.post("/jobs").status_code, 403)
        self.assertEqual(self.client.get("/", headers={"Host": "invalid.example"}).status_code, 400)

    def test_preview_and_clip_isolated(self):
        def fake_main(args, progress):
            folder = Path(args[args.index("--out-dir") + 1])
            count = int(args[args.index("--num-frames") + 1])
            progress(count, count)
            (folder / ("frame.png" if count == 1 else "output.mp4")).write_bytes(str(count).encode())

        with patch.object(web, "main", fake_main):
            paths = []
            for kind in ("image", "clip"):
                path = "/jobs/" + self.submit(kind=kind).json["key"]
                self.assertTrue(web.busy.acquire(timeout=5))
                web.busy.release()
                self.assertTrue(self.client.get(path).json["ready"])
                paths.append(path)
            self.assertNotEqual(*paths)
            for index, path in enumerate(paths):
                with self.client.get(path + "/result?download") as result:
                    self.assertEqual(result.data == b"1", index == 0)
                    self.assertIn("attachment", result.headers["Content-Disposition"])
