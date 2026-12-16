"""A completed render's PNGs, frame rate and optional soundtrack."""
import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from audio_video import mux_frames_with_audio

MANIFEST = "render.json"
PATTERN = "frame_%05d.png"
AUDIO = "source_audio.m4a"


def validate_frames(folder, first, count):
    if count < 1:
        raise ValueError("No rendered frames")
    for index in range(first, first + count):
        frame = folder / (PATTERN % index)
        if frame.is_symlink() or not frame.is_file() or not frame.stat().st_size:
            raise ValueError(f"Missing or empty frame: {frame.name}")


def save_manifest(folder, count, fps, audio_offset, has_audio):
    folder = Path(folder)
    validate_frames(folder, 0, count)
    manifest = {
        "version": 1,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "count": count, "fps": fps, "audio_offset": audio_offset, "has_audio": has_audio,
    }
    (folder / MANIFEST).write_text(json.dumps(manifest) + "\n", encoding="utf-8")


def read_manifest(folder):
    path = Path(folder) / MANIFEST
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 4096:
        raise ValueError("No valid frame-cache manifest")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or (
        data.get("version") != 1 or type(data.get("count")) is not int
        or data["count"] < 1 or type(data.get("fps")) not in (int, float)
        or not 0 < data["fps"] <= 240 or type(data.get("audio_offset")) not in (int, float)
        or not math.isfinite(data["audio_offset"]) or data["audio_offset"] < 0
        or type(data.get("has_audio")) is not bool or not isinstance(data.get("created"), str)
    ):
        raise ValueError("Invalid frame-cache manifest")
    datetime.fromisoformat(data["created"])
    return data


def encode_cache(folder, output, *, fps=None):
    folder = Path(folder).resolve()
    output = Path(output).resolve()
    if output.suffix.lower() != ".mp4" or output.exists():
        raise ValueError("Choose a new .mp4 output file")
    if (folder / MANIFEST).exists():
        data = read_manifest(folder)
        if fps is not None:
            raise ValueError("Saved frame cache already contains the original FPS")
        first, count, rate, offset = 0, data["count"], data["fps"], data["audio_offset"]
        audio = folder / AUDIO if data["has_audio"] else None
        if audio and (audio.is_symlink() or not audio.is_file() or not audio.stat().st_size):
            raise ValueError("Saved audio is missing")
    else:
        if fps is None or not 0 < fps <= 240:
            raise ValueError("Set --fps to the original frame rate for a legacy PNG folder")
        names = sorted(
            int(p.stem[6:]) for p in folder.glob("frame_*.png")
            if p.stem[6:].isdigit() and p.name == PATTERN % int(p.stem[6:])
        )
        if not names or names[-1] - names[0] + 1 != len(names):
            raise ValueError("Expected a contiguous sequence of frame_00000.png files")
        first, count, rate, offset, audio = names[0], len(names), fps, 0, None

    validate_frames(folder, first, count)
    return mux_frames_with_audio(
        str(folder / PATTERN), str(audio) if audio else None, str(output),
        fps=rate, start_number=first, audio_offset_s=offset, frame_count=count, overwrite=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Encode MP4 from cached PNGs, without rendering maps.")
    parser.add_argument("folder")
    parser.add_argument("output")
    parser.add_argument("--fps", type=float, help="Original frame rate (legacy PNG folder only; silent export)")
    options = parser.parse_args()
    try:
        print(encode_cache(options.folder, options.output, fps=options.fps))
    except (OSError, ValueError, RuntimeError) as e:
        parser.exit(1, f"{e}\n")
