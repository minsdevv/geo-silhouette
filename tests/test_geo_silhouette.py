"""
Automated test suite for geo_silhouette.
Covers:
  - vietnam_data: 34-province mapping, cache keys, S2 item selection
  - matcher: IoU math, rotation/box, coarse FFT search, foreign-land exclusion,
             high-res refinement recovery, coordinate transforms, province lookup
  - journey: haversine accuracy, idempotency, temporal slicing
  - audio_video: audio stream detection, extraction (with & without audio), muxing MP4
  - renderer: minimap rendering, tile labeling, final 1080x1920 PNG composition
  - main: frame reading, silhouette extraction (full & reference_box, auto polarity)
"""

import ast
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import box, mapping

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import audio_video
import build_notebook
import journey
import main as app_main
import matcher
import renderer
import tile_bank
import vietnam_data


class TestVietnamData(unittest.TestCase):
    def test_province_34_mapping_complete(self):
        gdf = vietnam_data.load_vietnam_provinces()
        self.assertEqual(len(gdf), 63)
        self.assertEqual(vietnam_data.TOTAL_PROVINCES, 34)
        self.assertEqual(gdf["province34"].nunique(), 34)
        self.assertFalse(gdf["province34"].isna().any())
        # Spot-check post-2025 mergers
        self.assertEqual(vietnam_data.PROVINCE_34["KienGiang"], "An Giang")
        self.assertEqual(vietnam_data.PROVINCE_34["PhuYen"], "Đắk Lắk")
        self.assertEqual(vietnam_data.PROVINCE_34["BaRia-VungTau"], "TP. Hồ Chí Minh")

    def test_select_s2_items_prefers_same_day_full_coverage(self):
        region = box(104.0, 10.0, 105.0, 11.0)
        # Same-day pair covering 100% with 5% cloud
        it_a1 = SimpleNamespace(
            datetime=dt.datetime(2024, 1, 10),
            geometry=mapping(box(103.9, 9.9, 104.6, 11.1)),
            properties={"platform": "sentinel-2b", "eo:cloud_cover": 5.0},
        )
        it_a2 = SimpleNamespace(
            datetime=dt.datetime(2024, 1, 10),
            geometry=mapping(box(104.5, 9.9, 105.1, 11.1)),
            properties={"platform": "sentinel-2b", "eo:cloud_cover": 5.0},
        )
        # Single tile from another day covering only 60% with 1% cloud
        it_b1 = SimpleNamespace(
            datetime=dt.datetime(2024, 2, 1),
            geometry=mapping(box(103.9, 9.9, 104.6, 11.1)),
            properties={"platform": "sentinel-2a", "eo:cloud_cover": 1.0},
        )
        chosen = vietnam_data._select_s2_items([it_b1, it_a1, it_a2], region)
        self.assertEqual(len(chosen), 2)
        self.assertTrue(all(it.datetime.date() == dt.date(2024, 1, 10) for it in chosen))

    def test_cache_path_deterministic(self):
        p1 = vietnam_data._cache_path("test", (1.0, 2.0), (100, 100))
        p2 = vietnam_data._cache_path("test", (1.0, 2.0), (100, 100))
        p3 = vietnam_data._cache_path("test", (1.0, 2.1), (100, 100))
        self.assertEqual(p1, p2)
        self.assertNotEqual(p1, p3)


class TestMatcher(unittest.TestCase):
    def test_iou_edge_cases(self):
        a = np.array([[1, 0], [0, 1]], dtype=np.uint8)
        b = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        z = np.zeros((2, 2), dtype=np.uint8)
        self.assertAlmostEqual(matcher.iou(a, a), 1.0)
        self.assertAlmostEqual(matcher.iou(a, b), 0.0)
        self.assertAlmostEqual(matcher.iou(z, z), 0.0)
        c = np.array([[1, 1], [0, 1]], dtype=np.uint8)
        self.assertAlmostEqual(matcher.iou(a, c), 2.0 / 3.0)

    def test_rotate_template_and_box(self):
        tmpl = np.zeros((30, 40), dtype=np.float32)
        tmpl[5:25, 10:30] = 1.0
        t0, b0 = matcher.rotate_template_and_box(tmpl, 0.0, 40)
        self.assertEqual(t0.shape, (30, 40))
        self.assertTrue(np.all(b0 == 1.0))

        t90, b90 = matcher.rotate_template_and_box(tmpl, 90.0, 40)
        self.assertEqual(t90.shape, (40, 30))
        self.assertGreater(b90.sum(), 1000)

    def test_coarse_search_recovers_shape_and_excludes_foreign(self):
        # Synthetic 400x400 map (ppd=100, bbox=(0, 0, 4, 4))
        # Asymmetric L-shape silhouette (60x80)
        sil = np.zeros((60, 80), dtype=np.float32)
        sil[10:50, 20:38] = 1.0
        sil[36:50, 20:60] = 1.0

        land = np.zeros((400, 400), dtype=np.uint8)
        foreign = np.zeros((400, 400), dtype=np.uint8)

        # Place valid copy of silhouette around (row=200, col=260) -> lat=2.0, lon=2.6
        patch = cv2.resize(sil, (40, 30), interpolation=cv2.INTER_NEAREST).astype(np.uint8)
        land[185:215, 240:280] = patch

        # Place identical copy near foreign land around (row=100, col=100)
        land[85:115, 80:120] = patch
        foreign[80:92, 80:120] = 1

        cands = matcher.coarse_iou_search(
            land, sil, foreign_mask=foreign, bbox=(0.0, 0.0, 4.0, 4.0),
            ppd=100, scales_deg=(0.40,), angle_step=30, top_k=3, nms_deg=0.3,
        )
        self.assertGreaterEqual(len(cands), 1)
        top = cands[0]
        # Must pick the valid island (lon~2.6, lat~2.0), NOT the foreign-adjacent one (lon~1.0, lat~3.0)
        self.assertGreater(top["iou"], 0.80)
        self.assertAlmostEqual(top["center_lon"], 2.6, delta=0.12)
        self.assertAlmostEqual(top["center_lat"], 2.0, delta=0.12)

    def test_highres_refinement_and_coord_roundtrip(self):
        # Asymmetric silhouette (96x128)
        sil = np.zeros((96, 128), dtype=np.float32)
        sil[15:80, 35:65] = 1.0
        sil[55:80, 35:95] = 1.0

        # Build a synthetic 900x900 HR mask containing sil rotated by 25° and shifted
        hr = np.zeros((900, 900), dtype=np.uint8)
        true_box_w = 320.0
        true_box_h = 240.0
        M_fwd = matcher.affine_hr_to_out(462.0, 438.0, true_box_w, true_box_h, 25.0, 128, 96)
        M_inv = cv2.invertAffineTransform(M_fwd)
        hr = cv2.warpAffine((sil > 0).astype(np.uint8), M_inv, (900, 900), flags=cv2.INTER_NEAREST)

        # Pass a slightly off coarse candidate (angle -20 -> base=20 vs true 25, shifted by ~12px)
        cand = {"center_lat": 10.0, "center_lon": 104.0, "width_deg": 0.20, "angle_deg": -20.0}
        res = matcher.refine_candidate_highres(cand, sil, fetch=lambda bbox, shape: hr)
        self.assertGreater(res["iou"], 0.94)
        self.assertAlmostEqual(res["angle_deg"], 25.0, delta=2.0)

        # Verify sil_points_to_lonlat maps center back to center_lon, center_lat
        lon_c, lat_c = matcher.sil_points_to_lonlat(res, [(64.0, 48.0)])[0]
        self.assertAlmostEqual(lon_c, res["center_lon"], places=6)
        self.assertAlmostEqual(lat_c, res["center_lat"], places=6)
        self.assertTrue(res["region_polygon"].is_valid)

    def test_provinces_in_polygon_phu_quoc(self):
        # Phú Quốc island -> An Giang (post-2025 34-province system)
        pq = box(103.90, 10.05, 104.08, 10.30)
        provs = matcher.provinces_in_polygon(pq)
        self.assertEqual(provs, ["An Giang"])


class TestJourney(unittest.TestCase):
    def test_haversine_hanoi_to_hcm(self):
        d = journey.haversine_km(21.0285, 105.8542, 10.8231, 106.6297)
        self.assertAlmostEqual(d, 1138.0, delta=20.0)
        self.assertAlmostEqual(journey.haversine_km(10.0, 104.0, 10.0, 104.0), 0.0)

    def test_journey_idempotent_and_monotonic(self):
        with tempfile.TemporaryDirectory() as td:
            jpath = os.path.join(td, "journey.json")
            s1 = journey.update_journey(jpath, 120, 10.12, 104.01, ["An Giang"], photos=4, iou=0.83)
            # Re-running same frame must NOT double count
            s1_dup = journey.update_journey(jpath, 120, 10.12, 104.01, ["An Giang"], photos=4, iou=0.83)
            self.assertAlmostEqual(s1["km"], s1_dup["km"], places=5)
            self.assertEqual(s1["photos"], s1_dup["photos"])
            self.assertEqual(s1["provinces_visited"], 1)

            # Adding frame 240 accumulates km, photos, and provinces
            s2 = journey.update_journey(jpath, 240, 16.05, 108.20, ["Đà Nẵng"], photos=4, iou=0.80)
            self.assertGreater(s2["km"], s1["km"] + 700.0)
            self.assertEqual(s2["photos"], 8)
            self.assertEqual(s2["provinces_visited"], 2)

            # Querying upto frame 120 ignores frame 240
            data = journey.load_journey(jpath)
            s_back = journey.journey_stats(data, 120)
            self.assertEqual(s_back["photos"], 4)
            self.assertEqual(s_back["provinces_visited"], 1)


class TestAudioVideo(unittest.TestCase):
    def test_extract_and_mux_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            # 1) Silent synthetic video -> has_audio_stream is False
            silent_mp4 = os.path.join(td, "silent.mp4")
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.5",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", silent_mp4],
                check=True,
            )
            self.assertFalse(audio_video.has_audio_stream(silent_mp4))
            self.assertFalse(audio_video.extract_audio_from_video(silent_mp4, os.path.join(td, "none.m4a")))

            # 2) Video with sine tone -> extract audio -> mux frames + audio
            av_mp4 = os.path.join(td, "with_audio.mp4")
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error",
                 "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.5",
                 "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5",
                 "-c:v", "libx264", "-c:a", "aac", "-pix_fmt", "yuv420p", av_mp4],
                check=True,
            )
            self.assertTrue(audio_video.has_audio_stream(av_mp4))
            audio_out = os.path.join(td, "audio.m4a")
            self.assertTrue(audio_video.extract_audio_from_video(av_mp4, audio_out))
            self.assertGreater(os.path.getsize(audio_out), 100)

            for i in range(5):
                Image.new("RGB", (64, 64), (i * 40, 20, 30)).save(os.path.join(td, f"frame_{i:04d}.png"))
            muxed = os.path.join(td, "muxed.mp4")
            audio_video.mux_frames_with_audio(os.path.join(td, "frame_%04d.png"), audio_out, muxed, fps=10)
            self.assertTrue(os.path.exists(muxed))
            self.assertTrue(audio_video.has_audio_stream(muxed))


class TestRendererAndMain(unittest.TestCase):
    def test_frame_to_silhouette_auto_polarity(self):
        # White background, dark subject in center -> auto-inverts so subject=1, bg=0
        img_light_bg = np.full((240, 320, 3), 245, dtype=np.uint8)
        img_light_bg[60:180, 100:220] = 10
        sil1 = app_main.frame_to_silhouette(img_light_bg, crop_mode="full", invert="auto")
        self.assertEqual(sil1.shape, (384, 512))
        self.assertEqual(sil1[0, 0], 0)
        self.assertEqual(sil1[192, 256], 1)

        # Black background, white subject in center -> keeps subject=1, bg=0
        img_dark_bg = np.full((240, 320, 3), 10, dtype=np.uint8)
        img_dark_bg[60:180, 100:220] = 245
        sil2 = app_main.frame_to_silhouette(img_dark_bg, crop_mode="full", invert="auto")
        self.assertEqual(sil2[0, 0], 0)
        self.assertEqual(sil2[192, 256], 1)

        # Pure black and pure white frames (intro/transitions) must not produce Otsu noise
        pure_black = np.zeros((240, 320, 3), dtype=np.uint8)
        pure_white = np.full((240, 320, 3), 255, dtype=np.uint8)
        self.assertEqual(app_main.frame_to_silhouette(pure_black, crop_mode="full", invert="no").sum(), 0)
        self.assertEqual(app_main.frame_to_silhouette(pure_white, crop_mode="full", invert="no").min(), 1)

        # Color video modes: red subject on green background (bg_diff, edge, adaptive)
        color_fr = np.full((240, 320, 3), (40, 180, 40), dtype=np.uint8)  # BGR green
        cv2.circle(color_fr, (160, 120), 60, (30, 30, 220), -1)          # BGR red subject
        for mode in ("bg_diff", "edge", "adaptive"):
            sil_c = app_main.frame_to_silhouette(color_fr, crop_mode="full", invert="no", binarize=mode)
            self.assertEqual(sil_c.shape, (384, 512))
            self.assertGreater(sil_c.sum(), 100)
        # bg_diff must cleanly isolate the red center circle from the green border
        sil_bg = app_main.frame_to_silhouette(color_fr, crop_mode="full", invert="no", binarize="bg_diff")
        self.assertEqual(sil_bg[0, 0], 0)
        self.assertEqual(sil_bg[192, 256], 1)

    def test_read_frame_out_of_range(self):
        with tempfile.TemporaryDirectory() as td:
            mp4 = os.path.join(td, "tiny.mp4")
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.2",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", mp4],
                check=True,
            )
            with self.assertRaises(ValueError):
                app_main.read_frame(mp4, 9999)

    def test_build_notebook_generates_valid_ipynb(self):
        with tempfile.TemporaryDirectory() as td:
            out_nb = os.path.join(td, "test_jpn.ipynb")
            build_notebook.write_kaggle_notebook(out_nb, country="JPN", binarize="edge", num_frames=60)
            with open(out_nb, encoding="utf-8") as f:
                nb = json.load(f)
            self.assertEqual(nb["nbformat"], 4)
            self.assertGreaterEqual(len(nb["cells"]), 7)
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    code = "".join(l for l in cell["source"] if not l.lstrip().startswith("!"))
                    ast.parse(code)
            cfg = "".join(nb["cells"][2]["source"])
            self.assertIn("COUNTRY = 'JPN'", cfg)
            self.assertIn("BINARIZE_MODE = 'edge'", cfg)
            self.assertIn("NUM_FRAMES = 60", cfg)

    def test_render_final_frame_dimensions_and_content(self):
        sil = np.zeros((384, 512), dtype=np.uint8)
        sil[40:340, 180:330] = 1
        sat = np.full((768, 1024, 3), (30, 80, 50), dtype=np.uint8)
        M = matcher.affine_hr_to_out(450, 450, 300, 225, 0.0, 512, 384)
        match = {
            "iou": 0.85,
            "center_lat": 10.1275,
            "center_lon": 104.0104,
            "width_km": 24.0,
            "search_bbox": (103.75, 9.88, 104.26, 10.38),
            "hr_size": 900,
            "M_warp": M,
            "sil_shape": (384, 512),
            "provinces": ["An Giang"],
        }
        stats = {"km": 1228.0, "provinces_visited": 1, "visited": ["An Giang"], "photos": 4, "altitude": 45.0}

        with tempfile.TemporaryDirectory() as td:
            out_png = os.path.join(td, "frame.png")
            renderer.render_final_frame(out_png, sat, sil, sil, match, stats, frame_idx=120)
            im = Image.open(out_png)
            self.assertEqual(im.size, (1080, 1920))
            arr = np.array(im)
            # Full-width satellite viewport (Tier 2: y=360..1128, x=28..1052) is non-black
            self.assertGreater(arr[380:1100, 40:1030].mean(), 20.0)
            # Bottom-left minimap (Tier 3: y=1154..1490, x=42..398) has red highlight pixels
            minimap_region = arr[1154:1490, 42:398]
            red_mask = (minimap_region[:, :, 0] > 180) & (minimap_region[:, :, 1] < 90)
            self.assertGreater(red_mask.sum(), 20)


class TestTileBank(unittest.TestCase):
    def test_mercator_tile_roundtrip(self):
        tx, ty = tile_bank.lonlat_to_tile(104.01, 10.13, 11)
        lo0, la0, lo1, la1 = tile_bank.tile_to_lonlat_bounds(tx, ty, 11)
        self.assertTrue(lo0 <= 104.01 <= lo1)
        self.assertTrue(la0 <= 10.13 <= la1)

    def test_rotate_crop_43_all_angles_no_clipping(self):
        sq = np.full((64, 64), 1, dtype=np.uint8)
        for ang in (0, 22.5, 45, 90, 135, 180, 270):
            out = tile_bank._rotate_crop_43(sq, ang, 32, 24, cv2.INTER_NEAREST)
            self.assertEqual(out.shape, (24, 32))
            self.assertEqual(out.min(), 1)

    def test_render_tile_grid_frame(self):
        sil = np.zeros((384, 512), dtype=np.uint8)
        sil[:, :120] = 1
        sil[:, 390:] = 1
        sat = np.full((768, 1024, 3), (25, 70, 50), dtype=np.uint8)
        tiles = [
            {"row": 0, "col": 0, "province": "Đắk Lắk", "lat": 13.0, "lon": 109.2, "alt": 20.0},
            {"row": 0, "col": 1, "province": "Cà Mau", "lat": 9.1, "lon": 105.1, "alt": 5.0},
            {"row": 1, "col": 0, "province": "An Giang", "lat": 10.2, "lon": 104.0, "alt": 15.0},
            {"row": 1, "col": 1, "province": "Quảng Trị", "lat": 16.8, "lon": 107.1, "alt": 12.0},
        ]
        grid_match = {"grid_size": 2, "accuracy": 0.962, "iou": 0.945, "tiles": tiles, "matched_mask": sil}
        stats = {"km": 2400.0, "provinces_visited": 4, "visited": ["An Giang", "Cà Mau"], "photos": 16, "altitude": 13.0}
        with tempfile.TemporaryDirectory() as td:
            out_png = os.path.join(td, "grid.png")
            renderer.render_tile_grid_frame(out_png, sat, sil, grid_match, stats, frame_idx=120)
            with Image.open(out_png) as im:
                self.assertEqual(im.size, (1080, 1920))
                arr = np.array(im)
                self.assertGreater(arr[380:1100, 40:1030].mean(), 20.0)
                minimap_region = arr[1154:1490, 42:398]
                red_mask = (minimap_region[:, :, 0] > 180) & (minimap_region[:, :, 1] < 90)
                self.assertGreater(red_mask.sum(), 20)

    def test_edge_weighted_query_emphasizes_contours(self):
        cell = np.zeros((48, 64), dtype=np.uint8)
        cell[:, 32:] = 1
        qw, ws, edge, sb = tile_bank._edge_weighted_query(cell, edge_weight=3.0)
        self.assertEqual(qw.shape, (24 * 32,))
        self.assertTrue(edge.any())
        # Edge pixels carry higher magnitude (4.0) than flat interior pixels (1.0)
        self.assertGreater(ws, float(24 * 32))
        self.assertAlmostEqual(float(np.abs(qw).max()), 4.0)

    def test_quadtree_subdivides_detailed_cells_only(self):
        # Create lightweight mock TileBank with flat water, flat land, and a half-land tile
        bank = object.__new__(tile_bank.VietnamTileBank)
        d_water = np.full((24, 32), -1.0, dtype=np.float32)
        d_land = np.full((24, 32), 1.0, dtype=np.float32)
        d_half = np.full((24, 32), -1.0, dtype=np.float32)
        d_half[:, 16:] = 1.0
        bank.descriptors = np.stack([d_water.ravel(), d_land.ravel(), d_half.ravel()], axis=0)
        bank.desc_bits = (bank.descriptors.reshape(-1, 24, 32) > 0).astype(np.uint8)
        bank.meta = [
            {"z": 11, "x": 0, "y": 0, "rot": 0, "lat": 12.0, "lon": 109.5, "province": "East Sea", "alt": 0.0},
            {"z": 11, "x": 1, "y": 1, "rot": 0, "lat": 15.0, "lon": 107.0, "province": "Đà Nẵng", "alt": 50.0},
            {"z": 11, "x": 2, "y": 2, "rot": 0, "lat": 10.1, "lon": 104.0, "province": "An Giang", "alt": 15.0},
        ]
        # Top-left quadrant is pure water; bottom-right has a complex diagonal curve -> only BR splits!
        sil = np.zeros((192, 256), dtype=np.uint8)
        cv2.circle(sil, (200, 150), 28, 1, -1)
        res = bank.match_quadtree(sil, max_depth=3, edge_weight=3.0, split_acc=0.98, split_edge_acc=0.95)
        self.assertTrue(res["is_quadtree"])
        sizes = [t["grid_size"] for t in res["tiles"]]
        # Pure-water root quadrants stay at 2x2 while detailed circle splits deeper
        self.assertIn(2, sizes)
        self.assertGreater(max(sizes), 2)


if __name__ == "__main__":
    unittest.main()
