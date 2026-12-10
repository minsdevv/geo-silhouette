"""
journey.py
Running statistics across rendered frames ("KM travelled", "Provinces X/34",
"Total photos"). Each processed frame stores its location in a JSON file keyed
by frame index, so stats for frame N only use frames <= N and re-running a
frame overwrites (never double counts) its entry.
"""

import json
import math
import os

START_POINT = (21.0285, 105.8542)  # Hà Nội: journey origin (lat, lon)


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km."""
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def load_journey(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"frames": {}}


def update_journey(path, frame_idx, lat, lon, provinces, photos=4, iou=None):
    """
    Record this frame and return cumulative stats up to and including it:
    {'km': float, 'provinces_visited': int, 'photos': int, 'frames': int}
    """
    data = load_journey(path)
    data["frames"][str(frame_idx)] = {
        "lat": lat, "lon": lon, "provinces": list(provinces), "photos": photos, "iou": iou,
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    return journey_stats(data, frame_idx)


def journey_stats(data, upto_frame):
    frames = sorted((int(k), v) for k, v in data["frames"].items() if int(k) <= upto_frame)
    km, prev = 0.0, START_POINT
    visited, photos = set(), 0
    for _, fr in frames:
        km += haversine_km(prev[0], prev[1], fr["lat"], fr["lon"])
        prev = (fr["lat"], fr["lon"])
        visited.update(fr["provinces"])
        photos += fr.get("photos", 1)
    return {"km": km, "provinces_visited": len(visited), "visited": sorted(visited),
            "photos": photos, "frames": len(frames)}
