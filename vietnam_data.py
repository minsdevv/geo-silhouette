"""
vietnam_data.py
Data access layer (all sources are free / open, served by Microsoft Planetary Computer):

  * Province boundaries ...... GADM 4.1 level-1 (63 legacy provinces) mapped to the
                               34 provinces in effect since 2025-07-01.
  * Land / water mask ........ ESA WorldCover 10m 2021 v200.
  * True-colour imagery ...... Sentinel-2 L2A "visual" (TCI) COGs.
  * Elevation ................ Copernicus DEM GLO-30.

Every remote read is cached on disk under ./cache so re-runs (and neighbouring
video frames) do not hit the network again.
"""

import hashlib
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds as window_from_bounds
from shapely.geometry import box, shape
from shapely.ops import unary_union

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "cache")
PROVINCES_PATH = os.path.join(BASE_DIR, "vietnam_provinces.geojson")
GADM_URL = "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_VNM_1.json"
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

# Search area (lon_min, lat_min, lon_max, lat_max) and coarse grid density.
VIETNAM_BBOX = (102.1, 8.4, 109.6, 23.4)
COARSE_PPD = 240  # pixels per degree (~460 m/px) -> 1800 x 3600 grid

# GDAL settings that make HTTP COG reads much faster.
GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_CACHEMAX": 512,
}

# --------------------------------------------------------------------------- #
# Provinces: 63 legacy GADM provinces -> 34 provinces (Resolution 202/2025/QH15)
# --------------------------------------------------------------------------- #
PROVINCE_34 = {
    "HaNoi": "Hà Nội", "ThuaThienHue": "Huế", "LaiChau": "Lai Châu",
    "DienBien": "Điện Biên", "SonLa": "Sơn La", "LangSon": "Lạng Sơn",
    "QuangNinh": "Quảng Ninh", "ThanhHoa": "Thanh Hóa", "NgheAn": "Nghệ An",
    "HaTinh": "Hà Tĩnh", "CaoBang": "Cao Bằng",
    "TuyenQuang": "Tuyên Quang", "HaGiang": "Tuyên Quang",
    "LaoCai": "Lào Cai", "YenBai": "Lào Cai",
    "ThaiNguyen": "Thái Nguyên", "BacKan": "Thái Nguyên",
    "PhuTho": "Phú Thọ", "VinhPhuc": "Phú Thọ", "HoaBinh": "Phú Thọ",
    "BacNinh": "Bắc Ninh", "BacGiang": "Bắc Ninh",
    "HungYen": "Hưng Yên", "ThaiBinh": "Hưng Yên",
    "HaiPhong": "Hải Phòng", "HaiDuong": "Hải Phòng",
    "NinhBinh": "Ninh Bình", "HaNam": "Ninh Bình", "NamDinh": "Ninh Bình",
    "QuangTri": "Quảng Trị", "QuangBinh": "Quảng Trị",
    "DaNang": "Đà Nẵng", "QuangNam": "Đà Nẵng",
    "QuangNgai": "Quảng Ngãi", "KonTum": "Quảng Ngãi",
    "GiaLai": "Gia Lai", "BinhDinh": "Gia Lai",
    "KhanhHoa": "Khánh Hòa", "NinhThuan": "Khánh Hòa",
    "LamDong": "Lâm Đồng", "DakNong": "Lâm Đồng", "BinhThuan": "Lâm Đồng",
    "DakLak": "Đắk Lắk", "PhuYen": "Đắk Lắk",
    "HoChiMinh": "TP. Hồ Chí Minh", "BinhDuong": "TP. Hồ Chí Minh",
    "BaRia-VungTau": "TP. Hồ Chí Minh",
    "DongNai": "Đồng Nai", "BinhPhuoc": "Đồng Nai",
    "TayNinh": "Tây Ninh", "LongAn": "Tây Ninh",
    "CanTho": "Cần Thơ", "SocTrang": "Cần Thơ", "HauGiang": "Cần Thơ",
    "VinhLong": "Vĩnh Long", "BenTre": "Vĩnh Long", "TraVinh": "Vĩnh Long",
    "DongThap": "Đồng Tháp", "TienGiang": "Đồng Tháp",
    "CaMau": "Cà Mau", "BacLieu": "Cà Mau",
    "AnGiang": "An Giang", "KienGiang": "An Giang",
}
TOTAL_PROVINCES = len(set(PROVINCE_34.values()))  # 34


def _cache_path(prefix, *key_parts):
    """Deterministic cache file path from arbitrary key parts."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    digest = hashlib.sha1(repr(key_parts).encode()).hexdigest()[:16]
    return os.path.join(CACHE_DIR, f"{prefix}_{digest}.npz")


def get_stac_catalog():
    """Open Microsoft Planetary Computer STAC catalog with automatic SAS signing."""
    import planetary_computer
    import pystac_client

    return pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)


@lru_cache(maxsize=8)
def load_country_provinces(iso3="VNM"):
    """
    Load GADM level-1 provinces/states/prefectures for ANY country (ISO3 code,
    e.g. 'VNM', 'JPN', 'KOR', 'THA', 'IDN', 'ITA', 'GBR', 'FRA', 'USA').
    Adds a clean 'province34' display-name column (using post-2025 34 provinces for VNM).
    """
    iso3 = iso3.upper()
    if iso3 == "VNM":
        path = PROVINCES_PATH
    else:
        os.makedirs(CACHE_DIR, exist_ok=True)
        path = os.path.join(CACHE_DIR, f"provinces_{iso3}.geojson")

    if not os.path.exists(path):
        import requests

        url = f"https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_{iso3}_1.json"
        print(f"Downloading {iso3} boundaries from {url} ...")
        r = requests.get(url, timeout=90)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)

    gdf = gpd.read_file(path)
    if iso3 == "VNM":
        gdf["province34"] = gdf["VARNAME_1"].map(PROVINCE_34)
        missing = gdf.loc[gdf["province34"].isna(), "VARNAME_1"].tolist()
        if missing:
            raise ValueError(f"No 34-province mapping for: {missing}")
    else:
        col = "NAME_1" if "NAME_1" in gdf.columns else gdf.columns[0]
        gdf["province34"] = gdf[col].astype(str).map(
            lambda s: re.sub(r"([a-z])del ", r"\1 del ", re.sub(r"(?<=[a-zà-ỹ])(?=[A-ZÀ-Ỹ])", " ", s))
        )
    return gdf


def country_bbox_for(iso3="VNM"):
    """Return a clean (lon_min, lat_min, lon_max, lat_max) search bbox for any ISO3 country."""
    iso3 = iso3.upper()
    if iso3 == "VNM":
        return VIETNAM_BBOX
    # Common huge / remote-island countries: focus on main archipelago/territory
    overrides = {
        "JPN": (128.0, 30.0, 146.5, 46.0),
        "USA": (-125.0, 24.5, -66.5, 49.5),
        "FRA": (-5.5, 41.2, 9.8, 51.3),
        "RUS": (27.0, 41.0, 179.0, 74.0),
    }
    if iso3 in overrides:
        return overrides[iso3]
    gdf = load_country_provinces(iso3)
    lo0, la0, lo1, la1 = gdf.total_bounds
    pad_x = max(0.3, (lo1 - lo0) * 0.04)
    pad_y = max(0.3, (la1 - la0) * 0.04)
    return (max(-179.9, float(lo0 - pad_x)), max(-84.0, float(la0 - pad_y)),
            min(179.9, float(lo1 + pad_x)), min(84.0, float(la1 + pad_y)))


def load_vietnam_provinces():
    """Load Vietnam provinces GeoDataFrame (backward-compatible wrapper)."""
    return load_country_provinces("VNM")


# --------------------------------------------------------------------------- #
# ESA WorldCover
# --------------------------------------------------------------------------- #
def _worldcover_items(bbox):
    catalog = get_stac_catalog()
    items = catalog.search(collections=["esa-worldcover"], bbox=list(bbox), max_items=800).items()
    return [it for it in items if "2021_v200" in it.id]


def _read_worldcover_into(item, bbox, out):
    """Read one WorldCover tile into the matching sub-window of `out` (in place)."""
    lon_min, lat_min, lon_max, lat_max = bbox
    out_h, out_w = out.shape
    with rasterio.Env(**GDAL_ENV), rasterio.open(item.assets["map"].href) as src:
        ib = src.bounds
        ix0, iy0 = max(lon_min, ib.left), max(lat_min, ib.bottom)
        ix1, iy1 = min(lon_max, ib.right), min(lat_max, ib.top)
        if ix0 >= ix1 or iy0 >= iy1:
            return
        c0 = int(round((ix0 - lon_min) / (lon_max - lon_min) * out_w))
        c1 = int(round((ix1 - lon_min) / (lon_max - lon_min) * out_w))
        r0 = int(round((lat_max - iy1) / (lat_max - lat_min) * out_h))
        r1 = int(round((lat_max - iy0) / (lat_max - lat_min) * out_h))
        if r1 <= r0 or c1 <= c0:
            return
        win = window_from_bounds(ix0, iy0, ix1, iy1, src.transform)
        arr = src.read(1, window=win, out_shape=(r1 - r0, c1 - c0), resampling=Resampling.nearest)
    sub = out[r0:r1, c0:c1]
    valid = arr != 0
    sub[valid] = arr[valid]


def _worldcover_mosaic(bbox, out_shape, max_workers=8):
    """Raw WorldCover class mosaic (80 = water, default where no tile exists)."""
    wc = np.full(out_shape, 80, dtype=np.uint8)
    items = _worldcover_items(bbox)
    # Tiles never overlap, so parallel in-place writes are safe.
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        list(ex.map(lambda it: _read_worldcover_into(it, bbox, wc), items))
    return wc


def build_coarse_country_mask(iso3="VNM", ppd=None, force_rebuild=False):
    """
    Build/load a coarse ESA WorldCover 10m land/water + foreign-land grid for ANY country (ISO3).
    Automatically picks a safe resolution (ppd) so huge countries stay fast in RAM.
    """
    iso3 = iso3.upper()
    bbox = country_bbox_for(iso3)
    lon_min, lat_min, lon_max, lat_max = bbox
    if ppd is None:
        max_span = max(lon_max - lon_min, lat_max - lat_min)
        ppd = COARSE_PPD if iso3 == "VNM" else int(np.clip(3600.0 / max(max_span, 1.0), 32, 240))

    width = int(round((lon_max - lon_min) * ppd))
    height = int(round((lat_max - lat_min) * ppd))
    transform = from_bounds(lon_min, lat_min, lon_max, lat_max, width, height)
    if iso3 == "VNM" and ppd == COARSE_PPD:
        cache_path = os.path.join(CACHE_DIR, f"vietnam_mask_v3_{COARSE_PPD}ppd.npz")
    else:
        cache_path = os.path.join(CACHE_DIR, f"mask_{iso3}_{ppd}ppd.npz")

    if os.path.exists(cache_path) and not force_rebuild:
        d = np.load(cache_path)
        return d["land_mask"], d["foreign_mask"], transform, bbox

    print(f"Building coarse land/water grid for {iso3} ({width}x{height}, {ppd} ppd) from ESA WorldCover 10m...")
    gdf = load_country_provinces(iso3)
    c_mask = rasterize(
        [(g, 1) for g in gdf.geometry], out_shape=(height, width),
        transform=transform, fill=0, dtype=np.uint8,
    )
    wc = _worldcover_mosaic(bbox, (height, width))
    land_all = (wc != 80) & (wc != 0)
    import cv2

    rad_px = max(3, int(round(ppd * 0.035)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad_px + 1, 2 * rad_px + 1))
    c_grown = cv2.dilate(c_mask, k) > 0
    land_mask = (land_all & c_grown).astype(np.uint8)
    foreign_mask = (land_all & ~c_grown).astype(np.uint8)

    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(cache_path, land_mask=land_mask, foreign_mask=foreign_mask)
    print(f"Cached {cache_path} (land {land_mask.mean()*100:.1f}%, foreign {foreign_mask.mean()*100:.1f}%)")
    return land_mask, foreign_mask, transform, bbox


def build_coarse_vietnam_mask(force_rebuild=False):
    """Coarse land/water grid for Vietnam (backward-compatible wrapper)."""
    return build_coarse_country_mask("VNM", ppd=COARSE_PPD, force_rebuild=force_rebuild)


def fetch_worldcover_region(bbox, out_shape):
    """High-res land (1) / water (0) mask for bbox, cached on disk."""
    bbox = tuple(round(float(v), 6) for v in bbox)
    path = _cache_path("wc", bbox, tuple(out_shape))
    if os.path.exists(path):
        return np.load(path)["mask"]
    wc = _worldcover_mosaic(bbox, tuple(out_shape), max_workers=4)
    mask = ((wc != 80) & (wc != 0)).astype(np.uint8)
    np.savez_compressed(path, mask=mask)
    return mask


# --------------------------------------------------------------------------- #
# Generic windowed COG -> EPSG:4326 grid reader
# --------------------------------------------------------------------------- #
def _read_cog_to_grid(href, bbox, out_shape, bands, native_res_m, dtype, resampling):
    """
    Read only the part of a (UTM) COG that overlaps bbox, at roughly the target
    resolution (GDAL picks the matching overview), and reproject it onto the
    EPSG:4326 grid defined by bbox/out_shape. Pixels without data stay 0.
    """
    lon_min, lat_min, lon_max, lat_max = bbox
    out_h, out_w = out_shape
    dst_transform = from_bounds(lon_min, lat_min, lon_max, lat_max, out_w, out_h)
    dst = np.zeros((len(bands), out_h, out_w), dtype=dtype)

    with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src:
        l, b, r, t = transform_bounds("EPSG:4326", src.crs, *bbox)
        ix0, iy0 = max(l, src.bounds.left), max(b, src.bounds.bottom)
        ix1, iy1 = min(r, src.bounds.right), min(t, src.bounds.top)
        if ix0 >= ix1 or iy0 >= iy1:
            return dst
        win = window_from_bounds(ix0, iy0, ix1, iy1, src.transform)

        # Target metres per output pixel -> downsample factor (never upsample).
        dst_res_m = (lat_max - lat_min) * 111_320.0 / out_h
        src_res_m = abs(src.transform.a) if src.crs.is_projected else native_res_m
        f = min(1.0, src_res_m / dst_res_m)
        rh, rw = max(1, int(np.ceil(win.height * f))), max(1, int(np.ceil(win.width * f)))
        data = src.read(bands, window=win, out_shape=(len(bands), rh, rw), resampling=resampling)
        win_tf = src.window_transform(win) * rasterio.Affine.scale(win.width / rw, win.height / rh)

        for i in range(len(bands)):
            reproject(
                source=data[i], destination=dst[i],
                src_transform=win_tf, src_crs=src.crs, src_nodata=0,
                dst_transform=dst_transform, dst_crs="EPSG:4326", dst_nodata=0,
                resampling=resampling,
            )
    return dst


# --------------------------------------------------------------------------- #
# Sentinel-2 L2A true colour
# --------------------------------------------------------------------------- #
def _select_s2_items(items, region):
    """
    Pick scenes covering `region`. Prefer a single acquisition day (seamless
    colours across MGRS tiles) with the lowest cloud cover; otherwise fall back
    to a greedy multi-day composite.
    """
    by_day = defaultdict(list)
    for it in items:
        by_day[(it.datetime.date(), it.properties.get("platform"))].append(it)

    best = None
    for group in by_day.values():
        union = unary_union([shape(it.geometry) for it in group])
        coverage = union.intersection(region).area / region.area
        cloud = float(np.mean([it.properties.get("eo:cloud_cover", 100) for it in group]))
        if coverage >= 0.999 and (best is None or cloud < best[0]):
            # keep only the tiles that actually touch the region
            best = (cloud, [it for it in group if shape(it.geometry).intersects(region)])
    if best:
        return best[1]

    chosen, covered = [], None
    for it in sorted(items, key=lambda i: i.properties.get("eo:cloud_cover", 100)):
        geom = shape(it.geometry).intersection(region)
        gain = geom if covered is None else geom.difference(covered)
        if gain.area / region.area < 0.002:
            continue
        chosen.append(it)
        covered = geom if covered is None else covered.union(geom)
        if covered.area / region.area >= 0.999 or len(chosen) >= 6:
            break
    return chosen


def fetch_sentinel2_rgb(bbox, out_shape, max_cloud=10, datetime_range="2023-01-01/2025-12-31"):
    """
    Real Sentinel-2 L2A true-colour (TCI) RGB for bbox on an EPSG:4326 grid.
    Returns (rgb uint8 HxWx3, source description). Cached on disk.
    """
    bbox = tuple(round(float(v), 6) for v in bbox)
    path = _cache_path("s2", bbox, tuple(out_shape), max_cloud, datetime_range)
    if os.path.exists(path):
        d = np.load(path)
        return d["rgb"], str(d["info"])

    region = box(*bbox)
    catalog = get_stac_catalog()
    items = list(catalog.search(
        collections=["sentinel-2-l2a"], intersects=region.__geo_interface__,
        datetime=datetime_range, query={"eo:cloud_cover": {"lt": max_cloud}}, max_items=80,
    ).items())
    if not items:
        raise RuntimeError(f"No Sentinel-2 scene with cloud < {max_cloud}% for {bbox}")
    chosen = _select_s2_items(items, region)

    def read(it):
        return _read_cog_to_grid(it.assets["visual"].href, bbox, out_shape, [1, 2, 3],
                                 10.0, np.uint8, Resampling.bilinear)

    with ThreadPoolExecutor(max_workers=6) as ex:
        scenes = list(ex.map(read, chosen))

    import cv2

    h, w = out_shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    filled = np.zeros((h, w), dtype=bool)
    kernel = np.ones((5, 5), np.uint8)
    for sc in scenes:
        sc = np.transpose(sc, (1, 2, 0))
        # Erode the valid area slightly: bilinear resampling darkens swath edges.
        valid = cv2.erode(np.all(sc > 0, axis=-1).astype(np.uint8), kernel).astype(bool)
        take = valid & ~filled
        rgb[take] = sc[take]
        filled |= take

    if not filled.all():
        # Inpaint any tiny residual gap instead of painting a flat colour strip.
        rgb = cv2.inpaint(rgb, (~filled).astype(np.uint8), 5, cv2.INPAINT_TELEA)

    info = "Sentinel-2 L2A " + ", ".join(
        f"{it.properties.get('s2:mgrs_tile', '?')}@{it.datetime.date()}" for it in chosen
    )
    np.savez_compressed(path, rgb=rgb, info=info)
    return rgb, info


# --------------------------------------------------------------------------- #
# Copernicus DEM
# --------------------------------------------------------------------------- #
def fetch_mean_altitude(bbox, land_mask=None, size=160):
    """
    Mean elevation (m) over land pixels of bbox from Copernicus DEM GLO-30.
    land_mask (optional, any resolution) restricts the average to land.
    Returns None if no DEM data is available.
    """
    bbox = tuple(round(float(v), 6) for v in bbox)
    path = _cache_path("dem", bbox, size)
    if os.path.exists(path):
        dem = np.load(path)["dem"]
    else:
        catalog = get_stac_catalog()
        items = list(catalog.search(collections=["cop-dem-glo-30"], bbox=list(bbox)).items())
        dem = np.zeros((size, size), dtype=np.float32)
        for it in items:
            part = _read_cog_to_grid(it.assets["data"].href, bbox, (size, size), [1],
                                     30.0, np.float32, Resampling.bilinear)[0]
            dem = np.where(part != 0, part, dem)
        np.savez_compressed(path, dem=dem)

    valid = dem > 0
    if land_mask is not None:
        import cv2

        lm = cv2.resize(land_mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
        valid &= lm > 0
    return float(dem[valid].mean()) if valid.any() else None


if __name__ == "__main__":
    lm, fm, _, bb = build_coarse_vietnam_mask()
    print("Mask ready:", lm.shape, "bbox:", bb)
