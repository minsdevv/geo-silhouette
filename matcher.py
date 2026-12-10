"""
matcher.py
Find where on Vietnam's real coastline a binary silhouette fits best.

Pipeline
  1. Coarse sweep (whole country): FFT cross-correlation gives the exact IoU of
     every position for each (scale, rotation) on a multi-resolution pyramid of
     the ESA WorldCover land mask. Windows touching foreign land are rejected.
  2. Refinement (top candidates, in parallel): fetch a 10m WorldCover patch on a
     locally metric grid (lon span corrected by cos(lat), so shapes are not
     stretched), run a grid search at half resolution, then a pattern-search
     (coordinate descent with step halving) on (x, y, rotation, scale) at full
     resolution.
"""

import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2
from shapely.geometry import Polygon

from vietnam_data import (
    COARSE_PPD,
    VIETNAM_BBOX,
    build_coarse_vietnam_mask,
    fetch_worldcover_region,
    load_vietnam_provinces,
)

HR_SIZE = 900  # pixels of the high-res refinement patch
KM_PER_DEG = 111.32
DEFAULT_SCALES_DEG = (0.083, 0.117, 0.158, 0.217, 0.29, 0.40, 0.53, 0.70)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def iou(a, b):
    """Intersection over Union of two binary arrays."""
    a, b = a > 0, b > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / float(union) if union else 0.0


def _downsample(mask, factor):
    """Area downsample of a binary mask (majority vote)."""
    if factor == 1:
        return mask.astype(np.float32)
    h, w = mask.shape
    small = cv2.resize(mask.astype(np.float32), (w // factor, h // factor), interpolation=cv2.INTER_AREA)
    return (small > 0.5).astype(np.float32)


def _downsample_any(mask, factor):
    """Downsample keeping a pixel set if ANY source pixel is set (for exclusion masks)."""
    if factor == 1:
        return mask.astype(np.uint8)
    h, w = mask.shape
    small = cv2.resize(mask.astype(np.float32), (w // factor, h // factor), interpolation=cv2.INTER_AREA)
    return (small > 0).astype(np.uint8)


def rotate_template_and_box(tmpl, angle_deg, target_w):
    """
    Resize template to target_w px (keeping aspect) and rotate it by angle_deg
    (counter-clockwise) on an enlarged canvas.
    Returns (rotated template, rotated full-rectangle mask), both float32 0/1.
    """
    h0, w0 = tmpl.shape
    target_w = max(4, int(round(target_w)))
    target_h = max(3, int(round(target_w * h0 / w0)))
    t_bin = (cv2.resize(tmpl.astype(np.float32), (target_w, target_h), interpolation=cv2.INTER_AREA) > 0.5)
    t_bin = t_bin.astype(np.float32)
    b_bin = np.ones_like(t_bin)
    if abs(angle_deg) < 1e-6:
        return t_bin, b_bin

    rad = math.radians(angle_deg)
    cos_a, sin_a = abs(math.cos(rad)), abs(math.sin(rad))
    new_w = int(math.ceil(round(target_w * cos_a + target_h * sin_a, 9)))
    new_h = int(math.ceil(round(target_w * sin_a + target_h * cos_a, 9)))
    M = cv2.getRotationMatrix2D((target_w / 2.0, target_h / 2.0), angle_deg, 1.0)
    M[0, 2] += (new_w - target_w) / 2.0
    M[1, 2] += (new_h - target_h) / 2.0
    t_rot = cv2.warpAffine(t_bin, M, (new_w, new_h), flags=cv2.INTER_NEAREST, borderValue=0)
    b_rot = cv2.warpAffine(b_bin, M, (new_w, new_h), flags=cv2.INTER_NEAREST, borderValue=0)
    return t_rot, b_rot


def _pick_level(width_px_full, min_px=14):
    """Coarsest power-of-two pyramid level (>=2) that keeps the template >= min_px wide."""
    ds = 2
    while width_px_full / (ds * 2) >= min_px:
        ds *= 2
    return ds


# --------------------------------------------------------------------------- #
# Stage 1: coarse FFT sweep
# --------------------------------------------------------------------------- #
def coarse_iou_search(
    land_mask,
    silhouette_bin,
    foreign_mask=None,
    bbox=VIETNAM_BBOX,
    ppd=COARSE_PPD,
    scales_deg=DEFAULT_SCALES_DEG,
    angle_step=10,
    top_k=6,
    min_land_frac=0.08,
    max_land_frac=0.90,
    max_foreign_frac=0.003,
    nms_deg=0.25,
):
    """
    Exact IoU for every position / scale / rotation via FFT cross-correlation.
    Returns up to top_k spatially diverse candidates sorted by IoU.
    """
    lon_min, _, _, lat_max = bbox
    angles = list(range(-180, 180, angle_step))
    levels = {}  # ds -> (H, W, pad shape, FFT(land), FFT(foreign))
    candidates = []

    for scale in scales_deg:
        ds = _pick_level(scale * ppd)
        if ds not in levels:
            M = _downsample(land_mask, ds)
            H, W = M.shape
            ph, pw = next_fast_len(H + 200), next_fast_len(W + 200)
            F_F = None
            if foreign_mask is not None and foreign_mask.any():
                F_F = rfft2(_downsample_any(foreign_mask, ds).astype(np.float32), s=(ph, pw), workers=-1)
            levels[ds] = (H, W, (ph, pw), rfft2(M, s=(ph, pw), workers=-1), F_F)
        H, W, s, F_M, F_F = levels[ds]
        eff_ppd = ppd / ds
        w_px = scale * eff_ppd

        # Rotated rectangle is identical for angle and angle+180 -> share its
        # land-area and foreign-area correlation maps.
        area_cache = {}
        for angle in angles:
            t_rot, b_rot = rotate_template_and_box(silhouette_bin, angle, w_px)
            th, tw = t_rot.shape
            if th >= H or tw >= W:
                continue
            area_T = float(t_rot.sum())
            if area_T < 8:
                continue
            box_area = float(b_rot.sum())

            inter = irfft2(F_M * rfft2(t_rot[::-1, ::-1], s=s, workers=-1), s=s, workers=-1)
            inter = inter[th - 1:H, tw - 1:W]
            key = (angle % 180, th, tw)
            if key not in area_cache:
                F_b = rfft2(b_rot[::-1, ::-1], s=s, workers=-1)
                am = irfft2(F_M * F_b, s=s, workers=-1)[th - 1:H, tw - 1:W]
                fa = None
                if F_F is not None:
                    fa = irfft2(F_F * F_b, s=s, workers=-1)[th - 1:H, tw - 1:W]
                area_cache[key] = (am, fa)
            area_M, foreign_area = area_cache[key]

            union = area_M + area_T - inter
            ok = (area_M >= min_land_frac * box_area) & (area_M <= max_land_frac * box_area)
            if foreign_area is not None:
                # Windows containing land of another country are not allowed.
                ok &= foreign_area <= max_foreign_frac * box_area
            score = np.where(ok, inter / np.maximum(union, 1e-6), 0.0)

            idx = int(np.argmax(score))
            best = float(score.flat[idx])
            if best <= 0.3:
                continue
            ry, rx = np.unravel_index(idx, score.shape)
            candidates.append({
                "iou": best,
                "center_lat": lat_max - (ry + th / 2.0) / eff_ppd,
                "center_lon": lon_min + (rx + tw / 2.0) / eff_ppd,
                "width_deg": w_px / eff_ppd,
                "angle_deg": float(angle),
            })

    candidates.sort(key=lambda c: c["iou"], reverse=True)
    diverse = []
    for c in candidates:
        if all(abs(c["center_lat"] - d["center_lat"]) >= nms_deg
               or abs(c["center_lon"] - d["center_lon"]) >= nms_deg for d in diverse):
            diverse.append(c)
        if len(diverse) >= top_k:
            break
    return diverse


# --------------------------------------------------------------------------- #
# Stage 2: high-resolution refinement
# --------------------------------------------------------------------------- #
def affine_hr_to_out(cx, cy, box_w, box_h, angle_deg, out_w, out_h):
    """
    2x3 affine mapping hr-patch pixels -> output pixels so that a box of
    (box_w, box_h) centred at (cx, cy), rotated by angle_deg, fills the output.
    """
    R = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    sx, sy = out_w / box_w, out_h / box_h
    M = R.copy()
    M[0, :] *= sx
    M[1, :] *= sy
    M[0, 2] += out_w / 2.0 - cx * sx
    M[1, 2] += out_h / 2.0 - cy * sy
    return M


def refine_candidate_highres(cand, silhouette_bin, fetch=fetch_worldcover_region):
    """Refine one coarse candidate on a 10m WorldCover patch. Returns a match dict."""
    sil = (silhouette_bin > 0.5).astype(np.uint8)
    h_s, w_s = sil.shape
    aspect = h_s / w_s
    sil_half = cv2.resize(sil, (w_s // 2, h_s // 2), interpolation=cv2.INTER_NEAREST)

    lat0, lon0 = cand["center_lat"], cand["center_lon"]
    coslat = max(0.1, math.cos(math.radians(lat0)))
    w_deg = cand["width_deg"]
    pad = 1.15 * max(w_deg, w_deg * aspect)
    # Lon span divided by cos(lat) -> square pixels in metres (locally metric grid).
    search_bbox = (lon0 - pad / coslat, lat0 - pad, lon0 + pad / coslat, lat0 + pad)
    hr = fetch(search_bbox, (HR_SIZE, HR_SIZE))
    deg_per_px = 2 * pad / HR_SIZE  # latitude degrees per pixel

    def evaluate(p, half=False):
        dx, dy, ang, sf = p
        box_w = w_deg * sf / deg_per_px
        target = sil_half if half else sil
        oh, ow = target.shape
        M = affine_hr_to_out(HR_SIZE / 2 + dx, HR_SIZE / 2 + dy, box_w, box_w * aspect, ang, ow, oh)
        warped = cv2.warpAffine(hr, M, (ow, oh), flags=cv2.INTER_NEAREST, borderValue=0)
        return iou(warped, target)

    base = -cand["angle_deg"]  # map is rotated opposite to the template

    # Grid search at half resolution
    grid = []
    for sf in (0.86, 0.93, 1.0, 1.07, 1.14):
        for da in (-10, -5, 0, 5, 10):
            for dx in range(-40, 41, 10):
                for dy in range(-40, 41, 10):
                    p = (dx, dy, base + da, sf)
                    grid.append((evaluate(p, half=True), p))
    grid.sort(key=lambda x: x[0], reverse=True)

    # Pattern search at full resolution from the 3 best grid seeds
    best_p, best_s = None, -1.0
    for _, seed in grid[:3]:
        p, s = list(seed), evaluate(seed)
        steps = [8.0, 8.0, 4.0, 0.04]
        min_steps = [0.5, 0.5, 0.25, 0.004]
        while any(st > mn for st, mn in zip(steps, min_steps)):
            improved = False
            for i in range(4):
                if steps[i] <= min_steps[i]:
                    continue
                for sign in (1, -1):
                    q = list(p)
                    q[i] += sign * steps[i]
                    sq = evaluate(q)
                    if sq > s:
                        p, s, improved = q, sq, True
                        break
            if not improved:
                steps = [st / 2 for st in steps]
        if s > best_s:
            best_p, best_s = p, s

    dx, dy, ang, sf = best_p
    box_w = w_deg * sf / deg_per_px
    box_h = box_w * aspect
    cx, cy = HR_SIZE / 2 + dx, HR_SIZE / 2 + dy
    M = affine_hr_to_out(cx, cy, box_w, box_h, ang, w_s, h_s)
    warped = cv2.warpAffine(hr, M, (w_s, h_s), flags=cv2.INTER_NEAREST, borderValue=0)

    match = {
        "iou": iou(warped, sil),
        "angle_deg": float(ang),
        "width_km": box_w * deg_per_px * KM_PER_DEG,
        "search_bbox": search_bbox,
        "hr_size": HR_SIZE,
        "M_warp": M,
        "matched_mask": (warped > 0).astype(np.uint8),
        "hr_mask": hr,
        "sil_shape": (h_s, w_s),
    }
    lon_c, lat_c = sil_points_to_lonlat(match, [(w_s / 2, h_s / 2)])[0]
    match["center_lon"], match["center_lat"] = lon_c, lat_c
    match["region_polygon"] = sil_rect_to_polygon(match, (0, 0, w_s, h_s))
    match["region_bbox"] = match["region_polygon"].bounds
    return match


def sil_points_to_lonlat(match, pts):
    """Map output (silhouette) pixel coordinates to (lon, lat)."""
    inv = cv2.invertAffineTransform(match["M_warp"])
    lon_min, _, lon_max, lat_max = match["search_bbox"]
    lon_per_px = (lon_max - lon_min) / match["hr_size"]
    lat_per_px = (match["search_bbox"][3] - match["search_bbox"][1]) / match["hr_size"]
    out = []
    for x, y in pts:
        hx = inv[0, 0] * x + inv[0, 1] * y + inv[0, 2]
        hy = inv[1, 0] * x + inv[1, 1] * y + inv[1, 2]
        out.append((lon_min + hx * lon_per_px, lat_max - hy * lat_per_px))
    return out


def sil_rect_to_polygon(match, rect):
    """Rotated lon/lat polygon of an axis-aligned rectangle (x0, y0, x1, y1) in output pixels."""
    x0, y0, x1, y1 = rect
    return Polygon(sil_points_to_lonlat(match, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))


def provinces_in_polygon(poly, gdf=None):
    """34-system province names intersecting poly, sorted by overlap area (desc)."""
    gdf = load_vietnam_provinces() if gdf is None else gdf
    hits = gdf[gdf.intersects(poly)]
    areas = {}
    for _, row in hits.iterrows():
        a = row.geometry.intersection(poly).area
        areas[row["province34"]] = areas.get(row["province34"], 0.0) + a
    return [k for k, _ in sorted(areas.items(), key=lambda kv: kv[1], reverse=True)]


# --------------------------------------------------------------------------- #
# Full pipeline
# --------------------------------------------------------------------------- #
def find_best_vietnam_match(silhouette, top_k=6, verbose=True):
    """
    silhouette: path to a PNG or a binary numpy array (1 = land/subject).
    Returns the best refined match dict (see refine_candidate_highres) plus
    'provinces' (34-system names) and 'coarse_candidates'.
    """
    if isinstance(silhouette, str):
        img = cv2.imread(silhouette, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(silhouette)
        sil = (img > 127).astype(np.float32)
    else:
        sil = (np.asarray(silhouette) > 0).astype(np.float32)

    land, foreign, _, _ = build_coarse_vietnam_mask()
    cands = coarse_iou_search(land, sil, foreign_mask=foreign, top_k=top_k)
    if not cands:
        raise RuntimeError("No candidate region found (silhouette empty or full?)")
    if verbose:
        print(f"Top {len(cands)} coarse candidates:")
        for i, c in enumerate(cands, 1):
            print(f"  #{i}: IoU={c['iou']*100:.2f}% lat={c['center_lat']:.4f} lon={c['center_lon']:.4f} "
                  f"width={c['width_deg']:.3f}° rot={c['angle_deg']:.0f}°")

    with ThreadPoolExecutor(max_workers=len(cands)) as ex:
        refined = list(ex.map(lambda c: refine_candidate_highres(c, sil), cands))
    if verbose:
        for i, r in enumerate(refined, 1):
            print(f"  Refined #{i}: IoU={r['iou']*100:.2f}% lat={r['center_lat']:.4f} "
                  f"lon={r['center_lon']:.4f} rot={r['angle_deg']:.1f}° width={r['width_km']:.1f} km")

    best = max(refined, key=lambda r: r["iou"])
    best["provinces"] = provinces_in_polygon(best["region_polygon"])
    best["coarse_candidates"] = cands
    return best
