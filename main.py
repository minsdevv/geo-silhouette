"""
main.py
Geo-Silhouette: render one frame (or a full MP4 clip with audio) of any
black-and-white or color video using real satellite imagery from any country.

Modes:
  --mode grid   (default) Adaptive Quadtree (2x2 -> 4x4 -> 8x8) independent tile
                matching via pre-indexed ESA WorldCover Tile Bank + cloudless
                Esri World Imagery (~96-99.6% MATCH).
  --mode single Single-region multi-scale FFT + Sentinel-2 L2A + Copernicus DEM.

Examples:
  python main.py --video input.mp4 --frame 120
  python main.py --video input.mp4 --country JPN --frame 0 --num-frames 150
  python main.py --video color.mp4 --country VNM --binarize edge --num-frames 150
"""

import argparse
import math
import os
import shutil
import time
import tempfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from audio_video import extract_audio_from_video, mux_frames_with_audio
from frame_cache import encode_cache, save_manifest
from journey import update_journey
from matcher import find_best_vietnam_match
from renderer import LEFT_H, LEFT_W, render_final_frame, render_tile_grid_frame
from tile_bank import VietnamTileBank, compose_tile_grid_rgb
from vietnam_data import fetch_mean_altitude, fetch_sentinel2_rgb

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SIL_SIZE = (512, 384)  # (w, h), 4:3

# Optional thumbnail crop for split-layout reference videos (x0, y0, x1, y1 fractions).
REFERENCE_BOX = (432 / 576, 358 / 1024, 496 / 576, 404 / 1024)


class Timer:
    """Tiny stage timer: `with T('name'):` prints the elapsed time."""

    def __init__(self):
        self.records = []

    def __call__(self, name):
        timer = self

        class _Ctx:
            def __enter__(self):
                self.t = time.perf_counter()

            def __exit__(self, *exc):
                dt = time.perf_counter() - self.t
                timer.records.append((name, dt))
                print(f"[{dt:6.2f}s] {name}")

        return _Ctx()


def read_frame(video_path, frame_idx):
    """Read one frame (BGR) from a video."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n and not 0 <= frame_idx < n:
        cap.release()
        raise ValueError(f"Frame {frame_idx} out of range (video has {n} frames)")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Failed to read frame {frame_idx}")
    return frame


def frame_to_silhouette(frame, crop_mode="full", invert="no", size=SIL_SIZE, binarize="otsu"):
    """
    Convert any video frame (B/W or color) into a binary silhouette (1 = land, 0 = water).

    crop_mode: 'full' (whole frame) or 'reference_box' (example.mp4 thumbnail).
    binarize:
      - 'otsu'     : grayscale Otsu (best for B/W or high-contrast videos)
      - 'adaptive' : adaptive Gaussian threshold (color videos with varying light)
      - 'edge'     : Canny contours + thicken (works on ANY complex color video)
      - 'bg_diff'  : LAB color distance from frame border (separates colored subject from bg)
    invert: 'no' (preserve polarity), 'yes', or 'auto' (background border -> 0).
    """
    if crop_mode == "reference_box":
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = REFERENCE_BOX
        frame = frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]

    if binarize == "bg_diff" and frame.ndim == 3:
        resized = cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC)
        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB).astype(np.float32)
        border_px = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]], axis=0)
        bg_med = np.median(border_px, axis=0)
        dist = np.linalg.norm(lab - bg_med, axis=-1)
        dist_u8 = np.clip(dist * 2.5, 0, 255).astype(np.uint8)
        _, binary = cv2.threshold(dist_u8, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    elif binarize == "edge" and frame.ndim == 3:
        resized = cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC)
        lab = cv2.GaussianBlur(cv2.cvtColor(resized, cv2.COLOR_BGR2LAB), (3, 3), 0)
        # Union of Canny edges across L, A, B channels catches isoluminant color boundaries (e.g. red on green)
        edges = np.maximum.reduce([cv2.Canny(lab[:, :, c], 30, 100) for c in range(3)])
        binary = (cv2.dilate(edges, np.ones((5, 5), np.uint8)) > 0).astype(np.uint8)
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_CUBIC)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        if binarize == "edge":
            edges = cv2.Canny(gray, 30, 100)
            binary = (cv2.dilate(edges, np.ones((5, 5), np.uint8)) > 0).astype(np.uint8)
        elif binarize == "adaptive":
            binary = cv2.adaptiveThreshold(
                gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 4
            )
        else:
            if gray.max() < 25:
                binary = np.zeros_like(gray, dtype=np.uint8)
            elif gray.min() > 230:
                binary = np.ones_like(gray, dtype=np.uint8)
            else:
                _, binary = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    if invert == "auto":
        border = np.concatenate([binary[0], binary[-1], binary[:, 0], binary[:, -1]])
        flip = border.mean() > 0.5
    else:
        flip = invert == "yes"
    if flip:
        binary = 1 - binary
    if binarize != "edge":
        binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return binary.astype(np.uint8)


def _matched_subregion(match):
    """Compute the tight lon/lat sub-bbox and land mask covering the rotated matched frame."""
    hr, M = match["hr_size"], match["M_warp"]
    h_s, w_s = match["sil_shape"]
    inv = cv2.invertAffineTransform(M)
    corners = np.array([[0, 0, 1], [w_s, 0, 1], [w_s, h_s, 1], [0, h_s, 1]], float) @ inv.T
    x0, y0 = np.clip(np.floor(corners.min(0)) - 8, 0, hr).astype(int)
    x1, y1 = np.clip(np.ceil(corners.max(0)) + 8, 0, hr).astype(int)

    region_w_px = math.hypot(*(corners[1] - corners[0]))
    k = int(np.clip(math.ceil(LEFT_W / region_w_px * 1.25), 1, 6))

    lon_min, lat_min, lon_max, lat_max = match["search_bbox"]
    lon_px, lat_px = (lon_max - lon_min) / hr, (lat_max - lat_min) / hr
    sub_bbox = (lon_min + x0 * lon_px, lat_max - y1 * lat_px, lon_min + x1 * lon_px, lat_max - y0 * lat_px)
    sub_land = match["hr_mask"][y0:y1, x0:x1]
    return sub_bbox, sub_land, (x0, y0, x1, y1), k


def satellite_panel(match, max_cloud, subregion=None):
    """Fetch Sentinel-2 for the matched region and warp straight into LEFT_W x LEFT_H."""
    sub_bbox, sub_land, (x0, y0, x1, y1), k = subregion or _matched_subregion(match)
    h_s, w_s = match["sil_shape"]
    M = match["M_warp"]
    rgb, info = fetch_sentinel2_rgb(sub_bbox, ((y1 - y0) * k, (x1 - x0) * k), max_cloud=max_cloud)

    to_hr = np.array([[1 / k, 0, x0], [0, 1 / k, y0], [0, 0, 1]])
    to_panel = np.diag([LEFT_W / w_s, LEFT_H / h_s, 1.0])
    M_full = to_panel @ np.vstack([M, [0, 0, 1]]) @ to_hr
    panel = cv2.warpAffine(rgb, M_full[:2], (LEFT_W, LEFT_H), flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REFLECT)
    return panel, info, sub_bbox, sub_land


def run_grid_mode(args, T):
    """High-accuracy adaptive Quadtree / grid mode for ANY country & B/W or color video."""
    cap = cv2.VideoCapture(args.video)
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open video")
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count and args.frame + args.num_frames > count:
            raise ValueError(f"Requested clip exceeds {count} frames")
        cache = os.path.abspath(args.frame_cache) if args.frame_cache else None
        parent = os.path.dirname(cache) if cache else args.out_dir
        if cache:
            os.makedirs(parent, exist_ok=True)
            if os.path.lexists(cache):
                raise ValueError(f"Frame cache already exists: {cache}")
        with tempfile.TemporaryDirectory(dir=parent) as work:
            result, fps, audio = _render_grid(args, T, cap, work)
            if cache:
                save_manifest(work, args.num_frames, fps, args.frame / fps, bool(audio))
                os.rename(work, cache)
                shutil.copyfile(os.path.join(cache, "journey.json"), os.path.join(args.out_dir, "journey.json"))
            else:
                os.replace(os.path.join(work, "journey.json"), os.path.join(args.out_dir, "journey.json"))
            if args.num_frames > 1:
                out_mp4 = args.output or os.path.join(args.out_dir, "output.mp4")
                with T("mux video + audio"):
                    if cache:
                        encode_cache(cache, out_mp4)
                    else:
                        mux_frames_with_audio(
                            os.path.join(work, "frame_%05d.png"), audio, out_mp4,
                            fps=fps, audio_offset_s=args.frame / fps,
                        )
                print(f"\nSaved video: {out_mp4}")
            return result
    finally:
        cap.release()


def _render_grid(args, T, cap, frames_dir):
    country = args.country.upper()
    with T(f"load TileBank ({country})"):
        bank = VietnamTileBank(country=country)

    audio_path = None
    if args.num_frames > 1 and not args.no_audio:
        path = os.path.join(frames_dir, "source_audio.m4a")
        if extract_audio_from_video(args.video, path):
            audio_path = path

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    journey_path = os.path.join(frames_dir, "journey.json")
    prev_tiles = None
    sea_set = {"East Sea", "Ocean"}
    for i in range(args.num_frames):
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Failed to read frame {args.frame+i}")
        fidx = args.frame + i
        sil = frame_to_silhouette(frame, args.crop_mode, args.invert, binarize=args.binarize)
        if i == 0:
            cv2.imwrite(os.path.join(args.out_dir, "silhouette.png"), sil * 255)

        if args.grid_size:
            res = bank.match_grid(sil, grid_size=args.grid_size, edge_weight=args.edge_weight)
        else:
            res = bank.match_quadtree(
                sil,
                max_depth=args.max_depth,
                edge_weight=args.edge_weight,
                uniform_contour=True,
                prev_tiles=prev_tiles,
            )
            prev_tiles = res["tiles"]

        panel = compose_tile_grid_rgb(res, LEFT_W, LEFT_H, country=country)
        provs = sorted(set(t["province"] for t in res["tiles"] if t["province"] not in sea_set))
        mean_lat = float(np.mean([t["lat"] for t in res["tiles"]]))
        mean_lon = float(np.mean([t["lon"] for t in res["tiles"]]))
        mean_alt = float(np.mean([t["alt"] for t in res["tiles"]]))

        stats = update_journey(journey_path, fidx, mean_lat, mean_lon, provs,
                               photos=len(res["tiles"]), iou=res["iou"])
        stats["altitude"] = mean_alt

        out_png = (
            os.path.join(frames_dir, f"frame_{i:05d}.png")
            if args.num_frames > 1
            else (args.output or os.path.join(args.out_dir, "frame.png"))
        )
        render_tile_grid_frame(out_png, panel, sil, res, stats, fidx, title=args.title, country=country)
        last_res = res
        if args.progress:
            args.progress(i + 1, args.num_frames)

        if args.num_frames == 1 or (i + 1) % 10 == 0 or i == args.num_frames - 1:
            tag = f"Quadtree({len(res['tiles'])} tiles, max {res['grid_size']}x{res['grid_size']})" if res.get("is_quadtree") else f"{res['grid_size']}x{res['grid_size']}"
            print(f"   Frame {fidx}: {tag} | "
                  f"MATCH={res['accuracy']*100:.2f}% | IoU={res['iou']*100:.2f}% | "
                  f"provinces={len(provs)} ({', '.join(provs[:4])})")

    return last_res, fps, audio_path


def main(argv=None, progress=None):
    p = argparse.ArgumentParser(description="Geo-Silhouette: satellite map video renderer")
    p.add_argument("--video", required=True, help="Path to input video (.mp4)")
    p.add_argument("--frame", type=int, default=0, help="Start frame index")
    p.add_argument("--num-frames", type=int, default=1, help="Number of frames (>1 renders an MP4 with audio)")
    p.add_argument("--mode", choices=["grid", "single"], default="grid",
                   help="'grid' = adaptive Quadtree (96-99%% match); 'single' = 1-region Sentinel-2")
    p.add_argument("--grid-size", type=int, choices=[2, 4, 8], default=None, help="Force uniform 2x2/4x4/8x8 (default: adaptive Quadtree)")
    p.add_argument("--max-depth", type=int, choices=[1, 2, 3], default=3, help="Quadtree max depth (1=2x2, 2=4x4, 3=8x8)")
    p.add_argument("--edge-weight", type=float, default=3.0, help="Extra weight on silhouette boundary pixels (0=plain accuracy)")
    p.add_argument("--country", default="VNM", help="ISO-3 country code (e.g. VNM, JPN, KOR, THA, IDN, ITA, GBR, FRA, USA)")
    p.add_argument("--binarize", choices=["otsu", "adaptive", "edge", "bg_diff"], default="otsu",
                   help="Binarization method: otsu (B/W), adaptive/edge/bg_diff (color videos)")
    p.add_argument("--crop-mode", choices=["full", "reference_box"], default="full",
                   help="'full' for standard videos; 'reference_box' for split-layout reference clips")
    p.add_argument("--invert", choices=["no", "yes", "auto"], default="no")
    p.add_argument("--no-audio", action="store_true", help="skip audio extraction")
    p.add_argument("--max-cloud", type=float, default=10.0)
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--title", default="", help="Optional top title (empty by default)")
    p.add_argument("--out-dir", default=os.path.join(BASE_DIR, "output"))
    p.add_argument("--output", default=None)
    p.add_argument("--frame-cache", help="New directory to retain completed video frames before encoding")
    args = p.parse_args(argv)
    args.progress = progress
    if args.frame < 0 or args.num_frames < 1:
        p.error("Frame must be non-negative and num-frames must be positive")
    if args.frame_cache and (args.mode != "grid" or args.num_frames < 2):
        p.error("--frame-cache requires grid mode with at least two frames")
    if args.mode == "single" and (args.country.upper() != "VNM" or args.num_frames != 1):
        p.error("Single mode supports one VNM frame only")

    os.makedirs(args.out_dir, exist_ok=True)
    T = Timer()
    t_all = time.perf_counter()

    if args.mode == "grid":
        res = run_grid_mode(args, T)
        print(f"Done in {time.perf_counter() - t_all:.2f}s")
        return res

    # ---- Single-region Sentinel-2 L2A mode ----
    out_png = args.output or os.path.join(args.out_dir, "frame.png")
    with T("extract silhouette"):
        sil = frame_to_silhouette(read_frame(args.video, args.frame), args.crop_mode,
                                  args.invert, binarize=args.binarize)
        cv2.imwrite(os.path.join(args.out_dir, "silhouette.png"), sil * 255)

    with T("match silhouette"):
        match = find_best_vietnam_match(sil, top_k=args.top_k)

    with T("satellite + elevation"):
        subregion = _matched_subregion(match)
        sub_bbox, sub_land = subregion[0], subregion[1]
        with ThreadPoolExecutor(max_workers=2) as ex:
            sat_future = ex.submit(satellite_panel, match, args.max_cloud, subregion)
            alt_future = ex.submit(fetch_mean_altitude, sub_bbox, sub_land)
            panel, info, _, _ = sat_future.result()
            altitude = alt_future.result()
        print("  ", info, f"| mean altitude {altitude:.1f} m" if altitude is not None else "")

    with T("render frame"):
        stats = update_journey(os.path.join(args.out_dir, "journey.json"), args.frame,
                               match["center_lat"], match["center_lon"], match["provinces"],
                               photos=4, iou=match["iou"])
        stats["altitude"] = altitude
        render_final_frame(out_png, panel, sil, match["matched_mask"], match, stats, args.frame, title=args.title)

    print(f"\nSaved {out_png}  (total {time.perf_counter() - t_all:.1f}s)")
    return match


if __name__ == "__main__":
    main()
