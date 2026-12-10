"""
renderer.py
Compose the 1080x1920 'Bad Apple but in Vietnam' frame (TikTok / Shorts layout):

  left  : real satellite imagery (single matched region OR adaptive 2x2 / 4x4
          independent Vietnam tiles), each tile labeled with its 34-system province
  right : ORIGINAL | SATELLITE • miss (orange highlight on mismatched pixels),
          Vietnam mini-map with red markers for matched locations, province header,
          and 6 stat cards (MATCH, MEAN ALTITUDE, KM TRAVELLED, FRAME, PLACES, PROVINCES)
"""

import os
from collections import Counter
from functools import lru_cache

import matplotlib.font_manager as fm
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from matcher import provinces_in_polygon, sil_rect_to_polygon
from vietnam_data import country_bbox_for, load_country_provinces

CANVAS_W, CANVAS_H = 1080, 1920
CARD_X, CARD_Y = 20, 640
LEFT_W, LEFT_H = 736, 552  # 4:3, exact silhouette aspect ratio
RIGHT_X = CARD_X + LEFT_W + 8
RIGHT_W = CANVAS_W - RIGHT_X - 20

COL_BG_PANEL = (18, 20, 23)
COL_BORDER = (40, 44, 52)
COL_TEXT_DIM = (135, 142, 155)
COL_LAND = (46, 92, 54)
COL_CURRENT = (232, 60, 48)
COL_VISITED = (130, 62, 55)
COL_MISS = (245, 130, 32)

FONT_CANDIDATES = {
    True: [
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    False: [
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
}


@lru_cache(maxsize=None)
def get_font(size, bold=False):
    """Bulletproof TrueType font loader (works on Arch, Ubuntu, and Kaggle via matplotlib)."""
    for p in FONT_CANDIDATES[bold]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    # Fallback to matplotlib's bundled DejaVuSans (always available everywhere)
    try:
        fp = fm.findfont("DejaVu Sans:weight=bold" if bold else "DejaVu Sans")
        if fp and os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    except Exception:
        pass
    return ImageFont.load_default()


def _text_w(draw, text, font):
    b = draw.textbbox((0, 0), text, font=font)
    return b[2] - b[0]


# --------------------------------------------------------------------------- #
# Mini-map (dynamic for ANY country ISO3)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=8)
def _simplified_provinces(country="VNM"):
    gdf = load_country_provinces(country)
    return [(row["province34"], row.geometry.simplify(0.01)) for _, row in gdf.iterrows()]


@lru_cache(maxsize=8)
def _total_regions(country="VNM"):
    return int(load_country_provinces(country)["province34"].nunique())


def render_minimap(width, height, current, visited, points, country="VNM"):
    """
    Dark mini-map for ANY country (ISO3), auto-fitted to its bounds,
    with Hoàng Sa / Trường Sa when country=='VNM' and red dots at matched tiles.
    """
    country = country.upper()
    img = Image.new("RGB", (width, height), COL_BG_PANEL)
    draw = ImageDraw.Draw(img)
    if country == "VNM":
        lon_min, lon_max, lat_min, lat_max = 101.8, 114.8, 7.8, 23.8
    else:
        lon_min, lat_min, lon_max, lat_max = country_bbox_for(country)
    scale = min((width - 16) / max(lon_max - lon_min, 1e-3), (height - 16) / max(lat_max - lat_min, 1e-3))
    ox = (width - (lon_max - lon_min) * scale) / 2
    oy = (height - (lat_max - lat_min) * scale) / 2

    def px(lon, lat):
        return ox + (lon - lon_min) * scale, oy + (lat_max - lat) * scale

    current_set, visited_set = set(current), set(visited)
    for name, geom in _simplified_provinces(country):
        fill = COL_LAND
        if name in current_set and len(points) <= 1:
            fill = COL_CURRENT
        elif name in visited_set and len(points) <= 1:
            fill = COL_VISITED
        polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
        for poly in polys:
            pts = [px(x, y) for x, y in poly.exterior.coords]
            if len(pts) >= 3:
                draw.polygon(pts, fill=fill)

    if country == "VNM":
        f = get_font(10)
        for label, (lon, lat) in (("Hoàng Sa", (112.0, 16.5)), ("Trường Sa", (113.5, 10.0))):
            x, y = px(lon, lat)
            for ddx, ddy in ((-6, 0), (0, 5), (5, -3), (8, 6)):
                draw.ellipse((x + ddx - 1.5, y + ddy - 1.5, x + ddx + 1.5, y + ddy + 1.5), fill=(120, 140, 125))
            draw.text((x - 18, y - 18), label, fill=(150, 155, 165), font=f)

    r_dot = 5 if len(points) == 1 else 3.5
    for lat, lon in points:
        mx, my = px(lon, lat)
        draw.ellipse(
            (mx - r_dot, my - r_dot, mx + r_dot, my + r_dot),
            fill=COL_CURRENT,
            outline=(255, 210, 190) if len(points) == 1 else None,
            width=1,
        )
    return img


def _make_miss_preview(orig_bin, matched_bin):
    """
    Render the 'SATELLITE • miss' thumbnail matching example.mp4:
      white = matched land, black = matched water, orange = mismatch (XOR).
    """
    o = orig_bin > 0
    m = matched_bin > 0
    rgb = np.zeros((*o.shape, 3), dtype=np.uint8)
    rgb[m & o] = (255, 255, 255)
    rgb[m ^ o] = COL_MISS
    return rgb


# --------------------------------------------------------------------------- #
# Shared frame composer
# --------------------------------------------------------------------------- #
def _compose_frame(
    output_path,
    satellite_rgb,
    silhouette_bin,
    matched_mask,
    tile_rects,
    match_pct,
    provs_ordered,
    map_points,
    stats,
    frame_idx,
    footer_text,
    title="",
    country="VNM",
):
    """
    tile_rects: list of (rx, ry, rw, rh, grid_size, label) normalized to [0..1] on LEFT_W x LEFT_H.
    Supports both uniform grids (2x2 / 4x4) and variable-size Quadtree cells (2x2 + 4x4 + 8x8).
    """
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    if title:
        f_title = get_font(54, bold=True)
        draw.text(((CANVAS_W - _text_w(draw, title, f_title)) // 2, 540), title, fill="white", font=f_title)

    # ---- Left: satellite grid / Quadtree ------------------------------------
    sat = Image.fromarray(satellite_rgb)
    if sat.size != (LEFT_W, LEFT_H):
        sat = sat.resize((LEFT_W, LEFT_H), Image.Resampling.LANCZOS)
    canvas.paste(sat, (CARD_X, CARD_Y))

    for rx_f, ry_f, rw_f, rh_f, cell_g, label in tile_rects:
        x0 = CARD_X + int(round(rx_f * LEFT_W))
        y0 = CARD_Y + int(round(ry_f * LEFT_H))
        x1 = CARD_X + int(round((rx_f + rw_f) * LEFT_W))
        y1 = CARD_Y + int(round((ry_f + rh_f) * LEFT_H))
        draw.rectangle([x0, y0, x1, y1], outline=(20, 24, 30), width=1 if cell_g >= 8 else 2)

        # Clean size-adapted province pills (omit tiny sea labels on 8x8 to keep view uncluttered)
        if cell_g >= 8 and label in ("East Sea", "Ocean"):
            continue
        if cell_g <= 2:
            f_pill, pxp, pyp, off = get_font(15, bold=True), 8, 5, 6
        elif cell_g <= 4:
            f_pill, pxp, pyp, off = get_font(11, bold=True), 5, 3, 5
        else:
            f_pill, pxp, pyp, off = get_font(8, bold=True), 3, 2, 3
        px, py = x0 + off, y0 + off
        b = draw.textbbox((0, 0), label, font=f_pill)
        pw = (b[2] - b[0]) + pxp * 2
        ph = (b[3] - b[1]) + pyp * 2
        if pw < (x1 - x0) - 4:
            draw.rounded_rectangle(
                [px, py, px + pw, py + ph],
                radius=3 if cell_g >= 8 else 4,
                fill=(15, 18, 24),
                outline=(55, 60, 72),
            )
            draw.text((px + pxp, py + pyp - b[1]), label, fill=(240, 242, 246), font=f_pill)

    draw.rectangle([CARD_X, CARD_Y, CARD_X + LEFT_W, CARD_Y + LEFT_H], outline=COL_BORDER, width=2)

    # ---- Right panel --------------------------------------------------------
    draw.rounded_rectangle([RIGHT_X, CARD_Y, RIGHT_X + RIGHT_W, CARD_Y + LEFT_H], radius=8,
                           fill=COL_BG_PANEL, outline=(36, 40, 48))
    inner_w = RIGHT_W - 24
    thumb_w = (inner_w - 8) // 2
    thumb_h = thumb_w * 3 // 4
    tx1, tx2, ty = RIGHT_X + 12, RIGHT_X + 12 + thumb_w + 8, CARD_Y + 12

    orig = Image.fromarray((silhouette_bin > 0).astype(np.uint8) * 255).convert("RGB")
    canvas.paste(orig.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS), (tx1, ty))
    miss_rgb = _make_miss_preview(silhouette_bin, matched_mask)
    canvas.paste(Image.fromarray(miss_rgb).resize((thumb_w, thumb_h), Image.Resampling.LANCZOS), (tx2, ty))
    for x in (tx1, tx2):
        draw.rectangle([x, ty, x + thumb_w, ty + thumb_h], outline=(55, 60, 70))

    f_cap = get_font(10, bold=True)
    draw.text((tx1, ty + thumb_h + 4), "ORIGINAL", fill=COL_TEXT_DIM, font=f_cap)
    draw.text((tx2, ty + thumb_h + 4), "SATELLITE ", fill=COL_TEXT_DIM, font=f_cap)
    draw.text((tx2 + _text_w(draw, "SATELLITE ", f_cap), ty + thumb_h + 4), "* miss", fill=COL_MISS, font=f_cap)

    map_y, map_h = ty + thumb_h + 22, 214
    sea_lbl = "East Sea" if country.upper() == "VNM" else "Ocean"
    provs = provs_ordered or [sea_lbl]
    canvas.paste(
        render_minimap(inner_w, map_h, provs, stats.get("visited", []), map_points, country=country),
        (tx1, map_y),
    )

    prov_y = map_y + map_h + 4
    draw.text((RIGHT_X + 14, prov_y), provs[0], fill="white", font=get_font(20, bold=True))
    unit = "provinces" if country.upper() == "VNM" else "regions"
    sub = f"+ {provs[1]} ({len(provs)} {unit})" if len(provs) > 1 else f"(1 {unit[:-1]})"
    draw.text((RIGHT_X + 14, prov_y + 28), sub, fill=COL_TEXT_DIM, font=get_font(12))

    alt = stats.get("altitude")
    total_reg = _total_regions(country)
    cards = [
        (f"{match_pct:.1f}%", "MATCH"),
        (f"{alt:.0f} m" if alt is not None else "-", "MEAN ALTITUDE"),
        (f"{stats['km']:,.0f}", "KM TRAVELLED"),
        (f"{frame_idx:,}", "FRAME"),
        (f"{stats['photos']:,}", "PLACES"),
        (f"{stats['provinces_visited']} / {total_reg}", "PROVINCES" if country.upper() == "VNM" else "REGIONS"),
    ]
    grid_y = prov_y + 52
    box_w, box_h, gap = (inner_w - 12) // 3, 62, 6
    f_val, f_lbl = get_font(16, bold=True), get_font(8, bold=True)
    for i, (val, lbl) in enumerate(cards):
        r, c = divmod(i, 3)
        bx, by = RIGHT_X + 12 + c * (box_w + gap), grid_y + r * (box_h + gap)
        draw.rounded_rectangle([bx, by, bx + box_w, by + box_h], radius=6, fill=(26, 29, 35), outline=(42, 46, 55))
        draw.text((bx + (box_w - _text_w(draw, val, f_val)) // 2, by + 12), val, fill="white", font=f_val)
        draw.text((bx + (box_w - _text_w(draw, lbl, f_lbl)) // 2, by + 42), lbl, fill=COL_TEXT_DIM, font=f_lbl)

    f_foot = get_font(16)
    draw.text(((CANVAS_W - _text_w(draw, footer_text, f_foot)) // 2, CARD_Y + LEFT_H + 22), footer_text,
              fill=COL_TEXT_DIM, font=f_foot)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        canvas.save(output_path, optimize=True)
        return output_path
    return canvas


# --------------------------------------------------------------------------- #
# Public renderers (single-region mode + adaptive tile-grid mode)
# --------------------------------------------------------------------------- #
def tile_labels(match):
    """Province (34-system) with largest overlap for each 2x2 quadrant, or 'East Sea'."""
    h, w = match["sil_shape"]
    rects = [(0, 0, w / 2, h / 2), (w / 2, 0, w, h / 2), (0, h / 2, w / 2, h), (w / 2, h / 2, w, h)]
    return [(provinces_in_polygon(sil_rect_to_polygon(match, r)) or ["East Sea"])[0] for r in rects]


def render_final_frame(output_path, satellite_rgb, silhouette_bin, matched_mask, match, stats,
                       frame_idx, title="", country="VNM"):
    """Render single-region Sentinel-2 match frame."""
    foot = (f"{match['center_lat']:.4f}N  {match['center_lon']:.4f}E  |  {match['width_km']:.1f} km wide"
            f"  |  ESA WorldCover + Sentinel-2")
    lbls = tile_labels(match)
    rects = [(c / 2, r / 2, 0.5, 0.5, 2, lbls[r * 2 + c]) for r in range(2) for c in range(2)]
    return _compose_frame(
        output_path=output_path,
        satellite_rgb=satellite_rgb,
        silhouette_bin=silhouette_bin,
        matched_mask=matched_mask,
        tile_rects=rects,
        match_pct=match["iou"] * 100.0,
        provs_ordered=match.get("provinces") or ["East Sea"],
        map_points=[(match["center_lat"], match["center_lon"])],
        stats=stats,
        frame_idx=frame_idx,
        footer_text=foot,
        title=title,
        country=country,
    )


def render_tile_grid_frame(output_path, satellite_rgb, silhouette_bin, grid_match, stats,
                           frame_idx, title="", country="VNM"):
    """Render uniform 2x2/4x4 or adaptive Quadtree (2x2->4x4->8x8) match frame for any country."""
    tiles = grid_match["tiles"]
    G_default = grid_match["grid_size"]
    rects = []
    for t in tiles:
        g = t.get("grid_size", G_default)
        rx = t.get("rx", t["col"] / g)
        ry = t.get("ry", t["row"] / g)
        rw = t.get("rw", 1.0 / g)
        rh = t.get("rh", 1.0 / g)
        rects.append((rx, ry, rw, rh, g, t["province"]))

    sea_set = {"East Sea", "Ocean"}
    prov_counts = Counter(t["province"] for t in tiles if t["province"] not in sea_set)
    provs_ordered = [p for p, _ in prov_counts.most_common()] or [("East Sea" if country.upper() == "VNM" else "Ocean")]
    map_points = [(t["lat"], t["lon"]) for t in tiles if t["province"] not in sea_set]
    if not map_points:
        map_points = [(tiles[0]["lat"], tiles[0]["lon"])]
    mode_lbl = f"Quadtree ({len(tiles)} tiles, max {G_default}x{G_default})" if grid_match.get("is_quadtree") else f"{G_default}x{G_default} grid"
    foot = f"{mode_lbl}  |  IoU {grid_match['iou']*100:.1f}%  |  ESA WorldCover + Esri World Imagery"
    return _compose_frame(
        output_path=output_path,
        satellite_rgb=satellite_rgb,
        silhouette_bin=silhouette_bin,
        matched_mask=grid_match["matched_mask"],
        tile_rects=rects,
        match_pct=grid_match["accuracy"] * 100.0,
        provs_ordered=provs_ordered,
        map_points=map_points,
        stats=stats,
        frame_idx=frame_idx,
        footer_text=foot,
        title=title,
        country=country,
    )
