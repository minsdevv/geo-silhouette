"""
tile_bank.py
High-detail pre-indexed Vietnam Tile Bank with:
  * Zoom levels z = 10, 11, 12, 13 (~5 km to 38 km real Vietnam coastlines,
    karst islands, Mekong canals, lagoons, rivers, reservoirs)
  * 32 rotations (step 11.25 deg) on z=10..12 + 16 rotations on z=13
  * Edge-Weighted Matching (3.5x contour weight) so fine recognizable shapes
    (fingers, hair, hat tips, thin limbs) are preserved instead of smoothed over
  * Adaptive Quadtree Subdivision (2x2 -> 4x4 -> 8x8 ONLY on detailed cells,
    keeping flat ocean/land background clean and large)
  * Cloudless Esri World Imagery + 5px coastal-feathered ocean harmonization
"""

import math
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import cv2
import numpy as np
import requests
from PIL import Image
from shapely.geometry import Point

from vietnam_data import (
    CACHE_DIR,
    build_coarse_country_mask,
    load_country_provinces,
)

DESC_H, DESC_W = 24, 32  # 4:3 descriptor (768 dims)
ESRI_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
TILE_CACHE_DIR = os.path.join(CACHE_DIR, "esri_tiles")


# --------------------------------------------------------------------------- #
# Web Mercator XYZ <-> lon/lat helpers
# --------------------------------------------------------------------------- #
def lonlat_to_tile(lon, lat, z):
    n = 2.0 ** z
    x = int((lon + 180.0) / 360.0 * n)
    lat_r = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    return x, y


def tile_to_lonlat_bounds(x, y, z):
    n = 2.0 ** z
    lon0 = x / n * 360.0 - 180.0
    lon1 = (x + 1) / n * 360.0 - 180.0
    lat1 = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n))))
    lat0 = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + 1) / n))))
    return lon0, lat0, lon1, lat1


def _sample_mercator_mask(grid, bbox, tile_bounds, size=64):
    """Sample an EPSG:4326 mask onto a Web Mercator square grid for exact XYZ alignment."""
    g_lon0, g_lat0, g_lon1, g_lat1 = bbox
    H, W = grid.shape
    lon0, lat0, lon1, lat1 = tile_bounds

    xs = np.linspace(lon0, lon1, size, endpoint=False) + (lon1 - lon0) / (2 * size)
    my1 = math.asinh(math.tan(math.radians(lat1)))
    my0 = math.asinh(math.tan(math.radians(lat0)))
    mys = np.linspace(my1, my0, size, endpoint=False) + (my0 - my1) / (2 * size)
    lats = np.degrees(np.arctan(np.sinh(mys)))

    cols = np.clip(((xs - g_lon0) / (g_lon1 - g_lon0) * W).astype(int), 0, W - 1)
    rows = np.clip(((g_lat1 - lats) / (g_lat1 - g_lat0) * H).astype(int), 0, H - 1)
    return grid[np.ix_(rows, cols)]


def _rotate_crop_43(img, angle_deg, out_w, out_h, interp=cv2.INTER_NEAREST):
    """
    Rotate a square image around its center and crop the largest exact inscribed
    out_w:out_h rectangle strictly inside the source square (zero border artifacts).
    """
    h, w = img.shape[:2]
    s = float(min(h, w))
    rad = math.radians(angle_deg)
    ca, sa = abs(math.cos(rad)), abs(math.sin(rad))
    ar = out_w / float(out_h)
    denom = max(ar * ca + sa, ar * sa + ca)
    crop_h = (s * 0.995) / denom
    crop_w = crop_h * ar

    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    sx, sy = out_w / crop_w, out_h / crop_h
    M[0, :] *= sx
    M[1, :] *= sy
    M[0, 2] += out_w / 2.0 - (w / 2.0) * sx
    M[1, 2] += out_h / 2.0 - (h / 2.0) * sy
    return cv2.warpAffine(img, M, (out_w, out_h), flags=interp, borderMode=cv2.BORDER_REFLECT)


def _edge_weighted_query(cell_bin, edge_weight=3.0):
    """
    Build an edge-weighted descriptor vector for a cell mask:
      pixels near the silhouette boundary get weight (1 + edge_weight),
      interior/background pixels get weight 1.0.
    Returns (weighted_q [768], weight_sum float, edge_mask [24,32] bool, small_bin [24,32] uint8).
    """
    small = cv2.resize(cell_bin.astype(np.float32), (DESC_W, DESC_H), interpolation=cv2.INTER_AREA)
    s_bin = (small > 0.5).astype(np.uint8)
    q_pm1 = np.where(s_bin > 0, 1.0, -1.0).astype(np.float32)

    if edge_weight > 0:
        grad = cv2.morphologyEx(s_bin, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        edge = (grad > 0)
        w = np.where(edge, 1.0 + edge_weight, 1.0).astype(np.float32)
    else:
        edge = np.zeros_like(s_bin, dtype=bool)
        w = np.ones_like(q_pm1, dtype=np.float32)

    return (w * q_pm1).ravel(), float(w.sum()), edge, s_bin


# --------------------------------------------------------------------------- #
# Tile Bank construction & matching
# --------------------------------------------------------------------------- #
class VietnamTileBank:
    """In-memory bank of rotated coastal/river/karst/land/sea tile descriptors for ANY country."""

    def __init__(self, country="VNM", zoom_levels=(10, 11, 12, 13), n_angles=32):
        self.country = country.upper()
        self.sea_label = "East Sea" if self.country == "VNM" else "Ocean"
        self.zoom_levels = zoom_levels
        self.n_angles = n_angles
        self.descriptors = None  # float32 [N, 768] in {-1, +1}
        self.desc_bits = None    # uint8 [N, 24, 32] in {0, 1}
        self.meta = []
        self.land_grid = None
        self.bbox = None
        self._load_or_build()

    def _load_or_build(self):
        os.makedirs(CACHE_DIR, exist_ok=True)
        suffix = f"_{self.country}" if self.country != "VNM" else ""
        cache_file = os.path.join(
            CACHE_DIR, f"tile_bank_v6{suffix}_z{'_'.join(map(str, self.zoom_levels))}_a{self.n_angles}.npz"
        )
        land, foreign, _, bbox = build_coarse_country_mask(self.country)
        self.land_grid, self.bbox = land, bbox
        if os.path.exists(cache_file):
            d = np.load(cache_file, allow_pickle=True)
            self.descriptors = d["descriptors"].astype(np.float32)
            self.desc_bits = (self.descriptors.reshape(-1, DESC_H, DESC_W) > 0).astype(np.uint8)
            self.meta = d["meta"].tolist()
            self._index_pure_tiles()
            return

        gdf = load_country_provinces(self.country)
        sindex = gdf.sindex

        def lookup_province(lon, lat):
            pt = Point(lon, lat)
            for idx in sindex.intersection(pt.bounds):
                if gdf.geometry.iloc[idx].contains(pt):
                    return gdf["province34"].iloc[idx]
            best_p, best_d = self.sea_label, 0.22
            for idx in sindex.intersection((lon - 0.22, lat - 0.22, lon + 0.22, lat + 0.22)):
                dist = gdf.geometry.iloc[idx].distance(pt)
                if dist < best_d:
                    best_d, best_p = dist, gdf["province34"].iloc[idx]
            return best_p

        descs = []
        meta = []
        pure_land_by_prov = {}
        pure_water_cands = []

        lon0, lat0, lon1, lat1 = bbox
        angles_fine = [i * (360.0 / self.n_angles) for i in range(self.n_angles)]
        angles_z13 = [i * (360.0 / max(8, self.n_angles // 2)) for i in range(max(8, self.n_angles // 2))]

        for z in self.zoom_levels:
            x0, y1 = lonlat_to_tile(lon0, lat0, z)
            x1, y0 = lonlat_to_tile(lon1, lat1, z)
            ang_list = angles_z13 if z >= 13 else angles_fine
            for tx in range(x0, x1 + 1):
                for ty in range(y0, y1 + 1):
                    tb = tile_to_lonlat_bounds(tx, ty, z)
                    if tb[2] <= lon0 or tb[0] >= lon1 or tb[3] <= lat0 or tb[1] >= lat1:
                        continue
                    if z >= 12:
                        _c0 = max(0, int((tb[0] - lon0) / (lon1 - lon0) * land.shape[1]))
                        _c1 = min(land.shape[1], int((tb[2] - lon0) / (lon1 - lon0) * land.shape[1]) + 1)
                        _r0 = max(0, int((lat1 - tb[3]) / (lat1 - lat0) * land.shape[0]))
                        _r1 = min(land.shape[0], int((lat1 - tb[1]) / (lat1 - lat0) * land.shape[0]) + 1)
                        if _r1 <= _r0 or _c1 <= _c0 or not land[_r0:_r1, _c0:_c1].any():
                            continue
                    f_patch = _sample_mercator_mask(foreign, bbox, tb, size=32 if z >= 13 else 48)
                    if f_patch.mean() > 0.002:
                        continue
                    l_patch = _sample_mercator_mask(land, bbox, tb, size=48 if z >= 13 else 64)
                    l_frac = float(l_patch.mean())
                    clat = (tb[1] + tb[3]) / 2.0
                    clon = (tb[0] + tb[2]) / 2.0

                    if l_frac < 0.015:
                        is_clean_sea = (
                            (clon > 108.5 and 11.5 < clat < 16.5 and (tx + ty) % 2 == 0)
                            if self.country == "VNM"
                            else ((tx + ty) % 3 == 0)
                        )
                        if z == 11 and is_clean_sea:
                            pure_water_cands.append((z, tx, ty, clat, clon))
                        continue

                    if l_frac > 0.985:
                        if z in (11, 12):
                            prov = lookup_province(clon, clat)
                            if prov != self.sea_label:
                                bucket = pure_land_by_prov.setdefault(prov, [])
                                # Collect up to 2 tiles per province (prefer z=11; use z=12 if province had none at z=11)
                                if (z == 11 and len(bucket) < 2) or (z == 12 and len(bucket) == 0):
                                    if not bucket or abs(tx - bucket[0][1]) + abs(ty - bucket[0][2]) >= 2:
                                        bucket.append((z, tx, ty, clat, clon))
                        continue

                    if z >= 13 and (l_frac < 0.06 or l_frac > 0.94):
                        continue

                    prov = lookup_province(clon, clat)
                    for ang in ang_list:
                        crop = _rotate_crop_43(l_patch, ang, DESC_W, DESC_H, cv2.INTER_NEAREST)
                        cf = float(crop.mean())
                        if cf < 0.025 or cf > 0.975:
                            continue
                        descs.append(np.where(crop > 0, 1.0, -1.0).astype(np.float32).ravel())
                        meta.append({"z": z, "x": tx, "y": ty, "rot": ang, "lat": clat, "lon": clon,
                                     "province": prov, "alt": 18.0 if prov != self.sea_label else 0.0})

        # Add spatially spread pure-water tiles (up to 24 across the whole bounding box)
        if pure_water_cands:
            step_w = max(1, len(pure_water_cands) // 24)
            for z, tx, ty, clat, clon in pure_water_cands[::step_w][:24]:
                descs.append(np.full(DESC_H * DESC_W, -1.0, dtype=np.float32))
                meta.append({"z": z, "x": tx, "y": ty, "rot": 0.0, "lat": clat, "lon": clon,
                             "province": self.sea_label, "alt": 0.0})

        # Interleave pure-land tiles round-robin across ALL provinces/regions!
        provs_sorted = sorted(pure_land_by_prov.keys())
        rng = np.random.default_rng(42)
        if len(provs_sorted) > 1:
            provs_sorted = [provs_sorted[i] for i in rng.permutation(len(provs_sorted))]
        for slot in range(2):
            for prov in provs_sorted:
                if slot < len(pure_land_by_prov[prov]):
                    z, tx, ty, clat, clon = pure_land_by_prov[prov][slot]
                    descs.append(np.full(DESC_H * DESC_W, 1.0, dtype=np.float32))
                    meta.append({"z": z, "x": tx, "y": ty, "rot": 0.0, "lat": clat, "lon": clon,
                                 "province": prov, "alt": 65.0})

        self.descriptors = np.stack(descs, axis=0)
        self.desc_bits = (self.descriptors.reshape(-1, DESC_H, DESC_W) > 0).astype(np.uint8)
        self.meta = meta
        self._index_pure_tiles()
        np.savez_compressed(cache_file, descriptors=self.descriptors.astype(np.int8), meta=np.array(meta, dtype=object))
        print(f"Built TileBank ({self.country}): {len(meta):,} patches, pure-land across {len(provs_sorted)} regions (cached to {cache_file})")

    def _index_pure_tiles(self):
        means = self.desc_bits.reshape(len(self.desc_bits), -1).mean(axis=1)
        self.pure_land_idxs = np.where(means > 0.999)[0].tolist()
        self.pure_water_idxs = np.where(means < 0.001)[0].tolist()

    def _match_cells(self, cells, edge_weight=3.0, diversify_flat=True):
        """
        Batch-match a list of binary cell masks via a single Edge-Weighted GEMM.
        Returns list of (best_idx, pixel_acc, edge_acc, weighted_score).
        """
        q_vecs, w_sums, edges, s_bins = [], [], [], []
        for cell in cells:
            qv, ws, ed, sb = _edge_weighted_query(cell, edge_weight=edge_weight)
            q_vecs.append(qv)
            w_sums.append(ws)
            edges.append(ed)
            s_bins.append(sb)
        Q = np.stack(q_vecs, axis=0)  # [M, 768]
        W_sum = np.array(w_sums, dtype=np.float32)[:, None]

        # Exact Edge-Weighted Score in one GEMM
        scores = (Q @ self.descriptors.T + W_sum) / (2.0 * W_sum)

        out = []
        used_flat = set()
        for idx in range(len(cells)):
            row_scores = scores[idx]
            best_i = int(np.argmax(row_scores))
            if diversify_flat and best_i in used_flat and row_scores[best_i] > 0.995:
                top_cands = np.where(row_scores >= row_scores[best_i] - 0.002)[0]
                for ci in top_cands:
                    if int(ci) not in used_flat:
                        best_i = int(ci)
                        break
            used_flat.add(best_i)
            pm = self.desc_bits[best_i]
            sb = s_bins[idx]
            ed = edges[idx]
            p_acc = float((pm == sb).mean())
            e_acc = float((pm[ed] == sb[ed]).mean()) if ed.any() else 1.0
            out.append((best_i, p_acc, e_acc, float(row_scores[best_i])))
        return out

    def match_grid(self, sil_bin, grid_size=4, edge_weight=3.0, diversify_flat=True):
        """Uniform GxG grid match using Edge-Weighted Scoring."""
        H, W = sil_bin.shape
        th, tw = H // grid_size, W // grid_size
        cells = [
            sil_bin[r * th:(r + 1) * th, c * tw:(c + 1) * tw]
            for r in range(grid_size) for c in range(grid_size)
        ]
        matched = self._match_cells(cells, edge_weight=edge_weight, diversify_flat=diversify_flat)

        chosen_tiles = []
        full_mask = np.zeros((H, W), dtype=np.uint8)
        for idx, (bi, p_acc, e_acc, w_sc) in enumerate(matched):
            r, c = divmod(idx, grid_size)
            m = dict(self.meta[bi])
            m.update({
                "meta_idx": bi, "grid_size": grid_size, "row": r, "col": c,
                "score": p_acc, "edge_score": e_acc, "w_score": w_sc,
                "rx": c / grid_size, "ry": r / grid_size, "rw": 1.0 / grid_size, "rh": 1.0 / grid_size,
            })
            chosen_tiles.append(m)
            full_mask[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = cv2.resize(
                self.desc_bits[bi], (tw, th), interpolation=cv2.INTER_NEAREST
            )

        sil_u8 = (sil_bin > 0).astype(np.uint8)
        pixel_acc = float((full_mask == sil_u8).mean())
        inter = float(np.logical_and(full_mask > 0, sil_u8 > 0).sum())
        union = float(np.logical_or(full_mask > 0, sil_u8 > 0).sum())
        iou_val = inter / union if union > 0 else pixel_acc
        return {
            "grid_size": grid_size,
            "is_quadtree": False,
            "accuracy": pixel_acc,
            "iou": iou_val,
            "tiles": chosen_tiles,
            "matched_mask": full_mask,
        }

    def match_quadtree(
        self,
        sil_bin,
        max_depth=3,
        edge_weight=3.0,
        split_acc=0.965,
        split_edge_acc=0.90,
        uniform_contour=True,
        prev_tiles=None,
        sticky_bonus=0.015,
        scene_id=0,
    ):
        """
        Adaptive Quadtree matching (levels: 1 -> 2x2, 2 -> 4x4, 3 -> 8x8):
          * uniform_contour=True (default): EVERY cell containing a silhouette
            boundary splits uniformly down to max_depth (e.g. 8x8) so the entire
            outline has completely uniform fineness, while pure water & pure land
            stay merged as large calm 2x2/4x4 tiles!
          * prev_tiles + sticky_bonus: temporal hysteresis prevents frame-to-frame
            tile flickering when a cell barely changed.
          * scene_id: rotates diverse all-province flat-land & flat-water tiles on
            scene cuts without introducing mid-scene flicker.
        """
        H, W = sil_bin.shape
        frontier = [(2, r, c) for r in range(2) for c in range(2)]
        final_tiles = []
        full_mask = np.zeros((H, W), dtype=np.uint8)
        max_g = 2 ** max_depth
        prev_map = {(t["grid_size"], t["row"], t["col"]): t["meta_idx"] for t in (prev_tiles or []) if "meta_idx" in t}
        if not hasattr(self, "pure_land_idxs"):
            self._index_pure_tiles()

        while frontier:
            # Split pure-boundary nodes directly when uniform_contour=True before running GEMM
            leaf_nodes, leaf_cells, next_frontier = [], [], []
            for G, r, c in frontier:
                y0, y1 = int(round(r * H / G)), int(round((r + 1) * H / G))
                x0, x1 = int(round(c * W / G)), int(round((c + 1) * W / G))
                cell = sil_bin[y0:y1, x0:x1]
                lf = float((cell > 0).mean())
                is_flat = (lf < 0.005) or (lf > 0.995)
                if uniform_contour and (G < max_g) and (not is_flat):
                    G2 = G * 2
                    for dr in (0, 1):
                        for dc in (0, 1):
                            next_frontier.append((G2, r * 2 + dr, c * 2 + dc))
                else:
                    leaf_nodes.append((G, r, c, y0, y1, x0, x1, is_flat, lf))
                    leaf_cells.append(cell)

            if leaf_cells:
                matched = self._match_cells(leaf_cells, edge_weight=edge_weight, diversify_flat=True)
                for (G, r, c, y0, y1, x0, x1, is_flat, lf), cell, (bi, p_acc, e_acc, w_sc) in zip(leaf_nodes, leaf_cells, matched):
                    if lf > 0.995 and self.pure_land_idxs:
                        bi = self.pure_land_idxs[(r * 7 + c * 13 + G * 3 + scene_id * 5) % len(self.pure_land_idxs)]
                        p_acc, e_acc, w_sc = 1.0, 1.0, 1.0
                    elif lf < 0.005 and self.pure_water_idxs:
                        bi = self.pure_water_idxs[(r * 5 + c * 11 + G * 3 + scene_id * 3) % len(self.pure_water_idxs)]
                        p_acc, e_acc, w_sc = 1.0, 1.0, 1.0
                    else:
                        # Temporal hysteresis on boundary tiles
                        prev_bi = prev_map.get((G, r, c))
                        if prev_bi is not None and prev_bi != bi and sticky_bonus > 0:
                            qv, ws, ed, sb = _edge_weighted_query(cell, edge_weight=edge_weight)
                            prev_sc = float((qv @ self.descriptors[prev_bi] + ws) / (2.0 * ws))
                            if prev_sc + sticky_bonus >= w_sc:
                                bi = prev_bi
                                pm = self.desc_bits[bi]
                                p_acc = float((pm == sb).mean())
                                e_acc = float((pm[ed] == sb[ed]).mean()) if ed.any() else 1.0
                                w_sc = prev_sc

                    needs_split = (
                        (not uniform_contour)
                        and (G < max_g)
                        and (not is_flat)
                        and (p_acc < split_acc or e_acc < split_edge_acc)
                    )
                    if needs_split:
                        G2 = G * 2
                        for dr in (0, 1):
                            for dc in (0, 1):
                                next_frontier.append((G2, r * 2 + dr, c * 2 + dc))
                    else:
                        full_mask[y0:y1, x0:x1] = cv2.resize(
                            self.desc_bits[bi], (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST
                        )
                        m = dict(self.meta[bi])
                        m.update({
                            "meta_idx": bi, "grid_size": G, "row": r, "col": c,
                            "score": p_acc, "edge_score": e_acc, "w_score": w_sc,
                            "rx": c / G, "ry": r / G, "rw": 1.0 / G, "rh": 1.0 / G,
                        })
                        final_tiles.append(m)
            frontier = next_frontier

        sil_u8 = (sil_bin > 0).astype(np.uint8)
        pixel_acc = float((full_mask == sil_u8).mean())
        inter = float(np.logical_and(full_mask > 0, sil_u8 > 0).sum())
        union = float(np.logical_or(full_mask > 0, sil_u8 > 0).sum())
        iou_val = inter / union if union > 0 else pixel_acc
        max_used_g = max(t["grid_size"] for t in final_tiles)
        return {
            "grid_size": max_used_g,
            "is_quadtree": True,
            "accuracy": pixel_acc,
            "iou": iou_val,
            "tiles": final_tiles,
            "matched_mask": full_mask,
        }

    def match_adaptive(self, sil_bin, threshold_2x2=0.955, edge_weight=3.0):
        """Legacy uniform 2x2 / 4x4 adaptive mode."""
        m2 = self.match_grid(sil_bin, grid_size=2, edge_weight=edge_weight)
        if m2["accuracy"] >= threshold_2x2:
            return m2
        m4 = self.match_grid(sil_bin, grid_size=4, edge_weight=edge_weight)
        return m4 if m4["accuracy"] >= m2["accuracy"] + 0.008 else m2


# --------------------------------------------------------------------------- #
# Esri World Imagery RGB tile fetcher + visual contrast harmonization
# --------------------------------------------------------------------------- #
_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "GeoSilhouetteVietnam/5.0"})


def fetch_esri_tile(z, x, y):
    """Fetch and cache a single 256x256 RGB Esri World Imagery tile."""
    os.makedirs(TILE_CACHE_DIR, exist_ok=True)
    path = os.path.join(TILE_CACHE_DIR, f"{z}_{x}_{y}.jpg")
    try:
        with Image.open(path) as im:
            return np.array(im.convert("RGB"))
    except OSError:
        pass  # Missing or incomplete cache entry.

    url = ESRI_URL.format(z=z, x=x, y=y)
    r = _SESSION.get(url, timeout=15)
    r.raise_for_status()
    with Image.open(BytesIO(r.content)) as im:
        rgb = np.array(im.convert("RGB"))
    # Other workers may be reading the same tile.
    with tempfile.NamedTemporaryFile(dir=TILE_CACHE_DIR, delete=False) as tmp:
        tmp.write(r.content)
    os.replace(tmp.name, path)
    return rgb


def _harmonize_tile_contrast(rgb, land_mask):
    """
    Harmonize both water tone AND land brightness so adjacent tiles never look like
    a jarring dark-forest vs bright-sand checkerboard, while preserving crisp natural
    satellite textures and a soft 5px coastal feather.
    """
    f_rgb = rgb.astype(np.float32)
    lm_bool = land_mask > 0
    lm_soft = cv2.GaussianBlur(lm_bool.astype(np.float32), (5, 5), 1.2)[..., None]
    water_soft = 1.0 - lm_soft

    ocean_tone = np.array([25.0, 50.0, 75.0], dtype=np.float32)
    water_clean = f_rgb * 0.25 + ocean_tone * 0.75

    # Softly pull extreme dark/bright land tiles toward a balanced target luminance (~118)
    if lm_bool.any():
        cur_lum = float(f_rgb[lm_bool].mean())
        target_lum = 118.0
        gain = np.clip(0.55 + 0.45 * (target_lum / max(cur_lum, 25.0)), 0.78, 1.55)
        land_lifted = np.clip(f_rgb * gain + 8.0, 0.0, 255.0)
    else:
        land_lifted = np.clip(f_rgb * 1.15 + 14.0, 0.0, 255.0)

    return np.clip(land_lifted * lm_soft + water_clean * water_soft, 0, 255).astype(np.uint8)


def compose_tile_grid_rgb(match_res, panel_w=736, panel_h=552, harmonize=True, country="VNM"):
    """
    Fetch all matched Esri tiles in parallel, rotate/crop/harmonize, and assemble
    either a uniform grid OR a variable-size Quadtree panel for any country!
    """
    land_grid, _, _, bbox = build_coarse_country_mask(country)

    def render_one(tile):
        x0 = int(round(tile["rx"] * panel_w))
        y0 = int(round(tile["ry"] * panel_h))
        x1 = int(round((tile["rx"] + tile["rw"]) * panel_w))
        y1 = int(round((tile["ry"] + tile["rh"]) * panel_h))
        cw, ch = x1 - x0, y1 - y0
        rgb = fetch_esri_tile(tile["z"], tile["x"], tile["y"])
        crop_rgb = _rotate_crop_43(rgb, tile["rot"], cw, ch, cv2.INTER_CUBIC)
        if not harmonize:
            return (x0, y0, x1, y1), crop_rgb
        if tile["province"] in ("East Sea", "Ocean"):
            crop_mask = np.zeros((ch, cw), dtype=np.uint8)
        else:
            tb = tile_to_lonlat_bounds(tile["x"], tile["y"], tile["z"])
            lp = _sample_mercator_mask(land_grid, bbox, tb, size=128)
            crop_mask = (_rotate_crop_43(lp, tile["rot"], cw, ch, cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
        return (x0, y0, x1, y1), _harmonize_tile_contrast(crop_rgb, crop_mask)

    with ThreadPoolExecutor(max_workers=12) as ex:
        rendered = list(ex.map(render_one, match_res["tiles"]))

    panel = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    for (x0, y0, x1, y1), crop in rendered:
        panel[y0:y1, x0:x1] = crop
    return panel
