"""
audio_video.py
ffmpeg helpers: pull the soundtrack out of the source video and mux rendered
frames + soundtrack into an MP4.
"""

import os
import shutil
import subprocess


def _ffmpeg():
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found in PATH (install it: sudo pacman -S ffmpeg / apt install ffmpeg)")
    return exe


def has_audio_stream(video_path):
    """True if the file contains at least one audio stream."""
    probe = shutil.which("ffprobe")
    if not probe:
        return True  # let ffmpeg decide
    res = subprocess.run(
        [probe, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", video_path],
        capture_output=True, text=True,
    )
    return bool(res.stdout.strip())


def extract_audio_from_video(video_path, out_audio_path):
    """
    Extract the audio track. Stream-copies (instant, lossless) when the codec
    fits the container, otherwise re-encodes to AAC 192k.
    Returns False if the video has no audio.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not has_audio_stream(video_path):
        return False

    base = [_ffmpeg(), "-y", "-loglevel", "error", "-i", video_path, "-vn", "-map", "0:a:0"]
    res = subprocess.run(base + ["-c:a", "copy", out_audio_path], capture_output=True, text=True)
    if res.returncode != 0:
        res = subprocess.run(base + ["-c:a", "aac", "-b:a", "192k", out_audio_path], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg audio extraction failed:\n{res.stderr[-800:]}")
    return True


def mux_frames_with_audio(frame_pattern, audio_path, out_video_path, fps=30, start_number=0, audio_offset_s=0.0,
                          *, frame_count=None, overwrite=True):
    """
    Encode PNG frames (e.g. 'frames/frame_%05d.png') to H.264 and add the audio.
    audio_offset_s lets a partial render (starting at frame N) stay in sync:
    pass N / fps.
    """
    cmd = [_ffmpeg(), "-y" if overwrite else "-n", "-loglevel", "error", "-framerate", str(fps),
           "-start_number", str(start_number), "-i", frame_pattern]
    if audio_path and os.path.exists(audio_path):
        if audio_offset_s:
            cmd += ["-ss", f"{audio_offset_s:.3f}"]
        cmd += ["-i", audio_path, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-af", "apad", "-shortest"]
    if frame_count is not None:
        cmd += ["-frames:v", str(frame_count)]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p", "-crf", "18",
            "-movflags", "+faststart", out_video_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg mux failed:\n{res.stderr[-800:]}")
    return out_video_path
