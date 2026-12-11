"""
renderer.py
Compose a 1080x1920 vertical (9:16) Geo-Silhouette frame using the 3-Tier Balanced
layout (original dark-charcoal palette):

  Top bar  : ORIGINAL | SATELLITE * miss thumbnails, active region name, big MATCH %
  Center   : Full-width 1024x768 (4:3, divisible by 2/4/8) satellite Quadtree
  Bottom   : Country mini-map with red matched-tile pins + 2x3 telemetry stat cards
"""

import os
from collections import Counter
from functools import lru_cache

import matplotlib.font_manager as fm
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import box as shapely_box

from matcher import provinces_in_polygon, sil_rect_to_polygon
from vietnam_data import country_bbox_for, load_country_provinces

CANVAS_W, CANVAS_H = 1080, 1920
CARD_X = 28
CARD_W = 1024
LEFT_W, LEFT_H = 1024, 768  # Exact 4:3 and divisible by 2, 4, and 8

TOP_Y, TOP_H = 200, 146
SAT_Y = TOP_Y + TOP_H + 14
BOT_Y, BOT_H = SAT_Y + LEFT_H + 14, 360

COL_BG = (0, 0, 0)
COL_PANEL = (18, 20, 23)
COL_BORDER = (36, 40, 48)
COL_TILE_BG = (26, 29, 35)
COL_TILE_BD = (42, 46, 55)
COL_GRID = (20, 24, 30)
COL_PILL_BG = (15, 18, 24)
COL_PILL_BD = (55, 60, 72)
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
    """Bulletproof TrueType font loader (Arch, Ubuntu, macOS, and Kaggle via matplotlib)."""
    for p in FONT_CANDIDATES[bold]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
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
# Mini-map (dynamic for ANY country ISO-3, antimeridian-safe)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=8)
def _simplified_provinces(country="VNM"):
    country = country.upper()
    gdf = load_country_provinces(country)
    bbox = country_bbox_for(country)
    max_span = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    tol = 0.06 if max_span > 40 else 0.01
    clip_poly = shapely_box(*bbox)
    out = []
    for _, row in gdf.iterrows():
        if row.geometry.intersects(clip_poly):
            out.append((row["province34"], row.geometry.intersection(clip_poly).simplify(tol)))
    return out


@lru_cache(maxsize=8)
def _total_regions(country="VNM"):
    return int(load_country_provinces(country)["province34"].nunique())


def render_minimap(width, height, current, visited, points, country="VNM"):
    """
    Dark mini-map for ANY country (ISO-3), auto-fitted to its bounds,
    with Hoàng Sa / Trường Sa when country=='VNM' and red pins at matched tiles.
    """
    country = country.upper()
    img = Image.new("RGB", (width, height), COL_PANEL)
    draw = ImageDraw.Draw(img)
    if country == "VNM":
        lon_min, lon_max, lat_min, lat_max = 101.8, 114.8, 7.8, 23.8
    else:
        lon_min, lat_min, lon_max, lat_max = country_bbox_for(country)
    scale = min((width - 20) / max(lon_max - lon_min, 1e-3), (height - 20) / max(lat_max - lat_min, 1e-3))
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
        polys = geom.geoms if hasattr(geom, "geoms") else [geom]
        for poly in polys:
            if poly.geom_type != "Polygon":
                continue
            pts = [px(x, y) for x, y in poly.exterior.coords]
            if len(pts) >= 3:
                draw.polygon(pts, fill=fill)

    if country == "VNM":
        f = get_font(11)
        for label, (lon, lat) in (("Hoàng Sa", (112.0, 16.5)), ("Trường Sa", (113.5, 10.0))):
            x, y = px(lon, lat)
            for ddx, ddy in ((-5, 0), (0, 4), (4, -2), (7, 5)):
                draw.ellipse((x + ddx - 1.5, y + ddy - 1.5, x + ddx + 1.5, y + ddy + 1.5), fill=(120, 140, 125))
            draw.text((x - 18, y - 18), label, fill=(150, 155, 165), font=f)

    r_dot = 5.0 if len(points) == 1 else 4.0
    for lat, lon in points:
        mx, my = px(lon, lat)
        draw.ellipse(
            (mx - r_dot, my - r_dot, mx + r_dot, my + r_dot),
            fill=COL_CURRENT,
            outline=(255, 220, 210) if len(points) == 1 else None,
            width=1,
        )
    return img


def _make_miss_preview(orig_bin, matched_bin):
    """SATELLITE * miss thumbnail: white = matched land, black = water, orange = mismatch."""
    o = orig_bin > 0
    m = matched_bin > 0
    rgb = np.zeros((*o.shape, 3), dtype=np.uint8)
    rgb[m & o] = (255, 255, 255)
    rgb[m ^ o] = COL_MISS
    return rgb


# --------------------------------------------------------------------------- #
# 3-Tier Balanced Frame Composer (Layout B)
# --------------------------------------------------------------------------- #
def _compose_frame(
    output_path,
    satellite_rgb,
    silhouette_bin,
    matched_mask,
    tile_rects,
    match_pct,
    iou_pct,
    provs_ordered,
    map_points,
    stats,
    frame_idx,
    subtitle_text,
    footer_text,
    title="",
    country="VNM",
):
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), COL_BG)
    draw = ImageDraw.Draw(canvas)

    if title:
        f_title = get_font(48, bold=True)
        draw.text(((CANVAS_W - _text_w(draw, title, f_title)) // 2, 118), title, fill="white", font=f_title)

    sea_lbl = "East Sea" if country.upper() == "VNM" else "Ocean"
    provs = provs_ordered or [sea_lbl]
    unit = "provinces" if country.upper() == "VNM" else "regions"

    # ---- TIER 1: Top Monitor Bar --------------------------------------------
    draw.rounded_rectangle([CARD_X, TOP_Y, CARD_X + CARD_W, TOP_Y + TOP_H], radius=10,
                           fill=COL_PANEL, outline=COL_BORDER)

    tw, th = 148, 111
    tx1, tx2, ty = CARD_X + 14, CARD_X + 14 + tw + 10, TOP_Y + 10
    orig = Image.fromarray((silhouette_bin > 0).astype(np.uint8) * 255).convert("RGB")
    canvas.paste(orig.resize((tw, th), Image.Resampling.LANCZOS), (tx1, ty))
    miss = Image.fromarray(_make_miss_preview(silhouette_bin, matched_mask))
    canvas.paste(miss.resize((tw, th), Image.Resampling.LANCZOS), (tx2, ty))
    draw.rectangle([tx1, ty, tx1 + tw, ty + th], outline=COL_PILL_BD)
    draw.rectangle([tx2, ty, tx2 + tw, ty + th], outline=COL_PILL_BD)

    f_cap = get_font(10, bold=True)
    draw.text((tx1, TOP_Y + 125), "ORIGINAL", fill=COL_TEXT_DIM, font=f_cap)
    draw.text((tx2, TOP_Y + 125), "SATELLITE ", fill=COL_TEXT_DIM, font=f_cap)
    draw.text((tx2 + _text_w(draw, "SATELLITE ", f_cap), TOP_Y + 125), "* miss", fill=COL_MISS, font=f_cap)

    m_str = f"{match_pct:.1f}%"
    f_big = get_font(44, bold=True)
    m_w = _text_w(draw, m_str, f_big)
    draw.text((CARD_X + CARD_W - 22 - m_w, TOP_Y + 28), m_str, fill="white", font=f_big)
    f_mlbl = get_font(12, bold=True)
    draw.text((CARD_X + CARD_W - 22 - _text_w(draw, "MATCH", f_mlbl), TOP_Y + 84), "MATCH", fill=COL_TEXT_DIM, font=f_mlbl)

    info_x = tx2 + tw + 28
    max_info_w = (CARD_X + CARD_W - 22 - m_w) - info_x - 16
    p0_txt = provs[0]
    f_prov = get_font(34, bold=True)
    for sz in (34, 28, 24, 20):
        f_prov = get_font(sz, bold=True)
        if _text_w(draw, p0_txt, f_prov) <= max_info_w:
            break
    while len(p0_txt) > 6 and _text_w(draw, p0_txt + "...", f_prov) > max_info_w and _text_w(draw, p0_txt, f_prov) > max_info_w:
        p0_txt = p0_txt[:-1]
    if p0_txt != provs[0]:
        p0_txt = p0_txt.rstrip() + "..."
    draw.text((info_x, TOP_Y + 22), p0_txt, fill="white", font=f_prov)

    f_sub = get_font(16)
    sub = f"+ {provs[1]} ({len(provs)} {unit})" if len(provs) > 1 else f"(1 {unit[:-1]})"
    if _text_w(draw, sub, f_sub) > max_info_w:
        while len(sub) > 8 and _text_w(draw, sub + "...", f_sub) > max_info_w:
            sub = sub[:-1]
        sub = sub.rstrip() + "..."
    draw.text((info_x, TOP_Y + 66), sub, fill=COL_TEXT_DIM, font=f_sub)
    draw.text((info_x, TOP_Y + 96), subtitle_text, fill=(102, 110, 122), font=get_font(13))

    # ---- TIER 2: Full-Width 1024x768 Satellite Viewport ---------------------
    sat = Image.fromarray(satellite_rgb)
    if sat.size != (LEFT_W, LEFT_H):
        sat = sat.resize((LEFT_W, LEFT_H), Image.Resampling.LANCZOS)
    canvas.paste(sat, (CARD_X, SAT_Y))

    for rx_f, ry_f, rw_f, rh_f, cell_g, label in tile_rects:
        x0 = CARD_X + int(round(rx_f * LEFT_W))
        y0 = SAT_Y + int(round(ry_f * LEFT_H))
        x1 = CARD_X + int(round((rx_f + rw_f) * LEFT_W))
        y1 = SAT_Y + int(round((ry_f + rh_f) * LEFT_H))
        draw.rectangle([x0, y0, x1, y1], outline=COL_GRID, width=1 if cell_g >= 8 else 2)

        if cell_g >= 8 and label in ("East Sea", "Ocean"):
            continue
        if cell_g <= 2:
            f_pill, pxp, pyp, off = get_font(16, bold=True), 8, 5, 8
        elif cell_g <= 4:
            f_pill, pxp, pyp, off = get_font(12, bold=True), 6, 3, 6
        else:
            f_pill, pxp, pyp, off = get_font(9, bold=True), 4, 2, 4
        b = draw.textbbox((0, 0), label, font=f_pill)
        pw, ph = (b[2] - b[0]) + pxp * 2, (b[3] - b[1]) + pyp * 2
        if pw < (x1 - x0) - 4:
            draw.rounded_rectangle(
                [x0 + off, y0 + off, x0 + off + pw, y0 + off + ph],
                radius=3 if cell_g >= 8 else 4,
                fill=COL_PILL_BG,
                outline=COL_PILL_BD,
            )
            draw.text((x0 + off + pxp, y0 + off + pyp - b[1]), label, fill=(240, 242, 246), font=f_pill)
    draw.rectangle([CARD_X, SAT_Y, CARD_X + LEFT_W, SAT_Y + LEFT_H], outline=COL_BORDER, width=2)

    # ---- TIER 3: Mini-Map + 2x3 Stat Cards ----------------------------------
    draw.rounded_rectangle([CARD_X, BOT_Y, CARD_X + CARD_W, BOT_Y + BOT_H], radius=10,
                           fill=COL_PANEL, outline=COL_BORDER)
    mw, mh = 356, BOT_H - 24
    canvas.paste(
        render_minimap(mw, mh, provs, stats.get("visited", []), map_points, country=country),
        (CARD_X + 14, BOT_Y + 12),
    )

    gx = CARD_X + 14 + mw + 16
    gw = CARD_W - (gx - CARD_X) - 16
    gy, gh = BOT_Y + 16, BOT_H - 32
    gap = 10
    bw = (gw - gap * 2) // 3
    bh = (gh - gap) // 2

    alt = stats.get("altitude")
    total_reg = _total_regions(country)
    cards = [
        (f"{iou_pct:.1f}%", "IOU SCORE"),
        (f"{alt:.0f} m" if alt is not None else "-", "MEAN ALTITUDE"),
        (f"{stats['km']:,.0f}", "KM TRAVELLED"),
        (f"{frame_idx:,}", "FRAME"),
        (f"{stats['photos']:,}", "PLACES"),
        (f"{stats['provinces_visited']} / {total_reg}", "PROVINCES" if country.upper() == "VNM" else "REGIONS"),
    ]
    f_val, f_lbl = get_font(22, bold=True), get_font(10, bold=True)
    for i, (val, lbl) in enumerate(cards):
        r, c = divmod(i, 3)
        bx, by = gx + c * (bw + gap), gy + r * (bh + gap)
        draw.rounded_rectangle([bx, by, bx + bw, by + bh], radius=6, fill=COL_TILE_BG, outline=COL_TILE_BD)
        draw.text((bx + (bw - _text_w(draw, val, f_val)) // 2, by + int(bh * 0.24)), val, fill="white", font=f_val)
        draw.text((bx + (bw - _text_w(draw, lbl, f_lbl)) // 2, by + int(bh * 0.66)), lbl, fill=COL_TEXT_DIM, font=f_lbl)

    f_foot = get_font(14)
    draw.text(((CANVAS_W - _text_w(draw, footer_text, f_foot)) // 2, BOT_Y + BOT_H + 18),
              footer_text, fill=(95, 102, 114), font=f_foot)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        canvas.save(output_path, optimize=True)
        return output_path
    return canvas


# --------------------------------------------------------------------------- #
# Public renderers (single-region mode + adaptive Quadtree/grid mode)
# --------------------------------------------------------------------------- #
def tile_labels(match):
    """Region with largest overlap for each 2x2 quadrant, or 'East Sea'."""
    h, w = match["sil_shape"]
    rects = [(0, 0, w / 2, h / 2), (w / 2, 0, w, h / 2), (0, h / 2, w / 2, h), (w / 2, h / 2, w, h)]
    return [(provinces_in_polygon(sil_rect_to_polygon(match, r)) or ["East Sea"])[0] for r in rects]


def render_final_frame(output_path, satellite_rgb, silhouette_bin, matched_mask, match, stats,
                       frame_idx, title="", country="VNM"):
    """Render single-region Sentinel-2 match frame."""
    sub = f"{match['center_lat']:.4f}N  {match['center_lon']:.4f}E  ·  {match['width_km']:.1f} km wide"
    foot = "ESA WorldCover 10m + Sentinel-2 L2A"
    lbls = tile_labels(match)
    rects = [(c / 2, r / 2, 0.5, 0.5, 2, lbls[r * 2 + c]) for r in range(2) for c in range(2)]
    iou_pct = match["iou"] * 100.0
    return _compose_frame(
        output_path=output_path,
        satellite_rgb=satellite_rgb,
        silhouette_bin=silhouette_bin,
        matched_mask=matched_mask,
        tile_rects=rects,
        match_pct=iou_pct,
        iou_pct=iou_pct,
        provs_ordered=match.get("provinces") or ["East Sea"],
        map_points=[(match["center_lat"], match["center_lon"])],
        stats=stats,
        frame_idx=frame_idx,
        subtitle_text=sub,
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
    sub = f"Quadtree ({len(tiles)} tiles, max {G_default}x{G_default})" if grid_match.get("is_quadtree") else f"{G_default}x{G_default} grid"
    foot = "ESA WorldCover 2021 + Esri World Imagery + GADM"
    return _compose_frame(
        output_path=output_path,
        satellite_rgb=satellite_rgb,
        silhouette_bin=silhouette_bin,
        matched_mask=grid_match["matched_mask"],
        tile_rects=rects,
        match_pct=grid_match["accuracy"] * 100.0,
        iou_pct=grid_match["iou"] * 100.0,
        provs_ordered=provs_ordered,
        map_points=map_points,
        stats=stats,
        frame_idx=frame_idx,
        subtitle_text=sub,
        footer_text=foot,
        title=title,
        country=country,
    )
