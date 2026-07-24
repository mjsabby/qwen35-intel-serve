"""Qwen image/video decoding and a small content-addressed media cache.

Images stay as source-resolution RGB for the checkpoint's own processor.
Videos are sampled with Qwen's 2-fps, 4..768-frame policy by the system
FFmpeg, then the checkpoint processor performs the reference resize,
normalization, temporal patching and merge ordering. Audio decoding remains
as a compatibility helper, but Qwen3.5/3.6 requests reject audio explicitly.
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import tempfile
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np


def load_image(data: bytes) -> np.ndarray:
    """bytes (png/jpg/...) -> uint8 [H, W, 3] via PIL."""
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert("RGB")
    return np.asarray(im, dtype=np.uint8)


@dataclass(frozen=True)
class DecodedVideo:
    """Sampled RGB frames plus original-timeline metadata for Qwen timestamps."""

    frames: np.ndarray
    metadata: dict


def _rate(value: str | None) -> float | None:
    if not value or value in ("0/0", "N/A"):
        return None
    try:
        if "/" in value:
            n, d = value.split("/", 1)
            return float(n) / float(d)
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def load_video(data: bytes, target_fps: float = 2.0,
               max_frames: int = 768,
               max_decoded_bytes: int = 512 * 1024 * 1024) -> DecodedVideo:
    """Encoded video bytes -> sampled uint8 RGB frames.

    FFmpeg is invoked without a shell and with local-only protocols. The
    decoded-frame budget prevents long 4K uploads from expanding to many GiB
    before Qwen's processor can spatially resize them; when it binds, frames
    remain uniformly sampled over the full duration.
    """
    if not data:
        raise ValueError("empty video")
    with tempfile.NamedTemporaryFile(suffix=".video") as f:
        f.write(data)
        f.flush()
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
             "-select_streams", "v:0",
             "-show_entries",
             "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration:"
             "format=duration",
             "-of", "json", f.name],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
            timeout=30)
        if probe.returncode:
            raise ValueError(
                "video probe failed: "
                + probe.stderr.decode("utf-8", "replace").strip())
        try:
            info = json.loads(probe.stdout)
            stream = info["streams"][0]
            width, height = int(stream["width"]), int(stream["height"])
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise ValueError("video has no readable video stream") from e
        fps = (_rate(stream.get("avg_frame_rate"))
               or _rate(stream.get("r_frame_rate")) or 24.0)
        duration = (_rate(stream.get("duration"))
                    or _rate((info.get("format") or {}).get("duration")))
        try:
            total = int(stream.get("nb_frames") or 0)
        except ValueError:
            total = 0
        if total <= 0 and duration:
            total = max(1, int(round(duration * fps)))
        if total <= 0:
            raise ValueError("video frame count/duration is unavailable")
        if not duration or duration <= 0:
            duration = total / fps

        wanted = int(total / fps * target_fps)
        wanted = min(max(wanted, min(4, total)), max_frames, total)
        bytes_per_frame = width * height * 3
        if bytes_per_frame <= 0:
            raise ValueError("invalid video dimensions")
        budget_frames = max(1, max_decoded_bytes // bytes_per_frame)
        wanted = min(wanted, budget_frames)
        indices = np.linspace(0, total - 1, wanted).round().astype(int)
        select = "+".join(f"eq(n\\,{int(i)})" for i in indices)

        decoded = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error",
             "-protocol_whitelist", "file,pipe", "-noautorotate", "-i", f.name,
             "-map", "0:v:0", "-an", "-sn", "-dn",
             "-vf", f"select={select}", "-fps_mode", "passthrough",
             "-frames:v", str(wanted),
             "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
            timeout=120)
    if decoded.returncode:
        raise ValueError(
            "video decode failed: "
            + decoded.stderr.decode("utf-8", "replace").strip())
    frame_bytes = width * height * 3
    count = len(decoded.stdout) // frame_bytes
    if count < 1 or len(decoded.stdout) % frame_bytes:
        raise ValueError("video decoder returned an incomplete frame")
    frames = np.frombuffer(decoded.stdout, dtype=np.uint8).reshape(
        count, height, width, 3).copy()
    metadata = {
        "total_num_frames": total,
        "fps": fps,
        "width": width,
        "height": height,
        "duration": duration,
        "video_backend": "ffmpeg",
        "frames_indices": indices[:count].tolist(),
    }
    return DecodedVideo(frames=frames, metadata=metadata)


def load_audio(data: bytes, target_rate: int = 16000) -> np.ndarray:
    """bytes (wav/flac/ogg/mp3) -> mono float64 [-1, 1] at target_rate."""
    import soundfile as sf
    from scipy.signal import resample_poly
    x, rate = sf.read(io.BytesIO(data), dtype="float64", always_2d=True)
    mono = x.mean(axis=1)
    if rate != target_rate:
        from math import gcd
        g = gcd(int(rate), int(target_rate))
        mono = resample_poly(mono, target_rate // g, rate // g)
    return np.clip(mono, -1.0, 1.0)


class EmbedCache:
    """FIFO cache keyed by content hash — repeated media skip the encoder."""

    def __init__(self, capacity: int = 16):
        self.capacity = capacity
        self._d: OrderedDict[str, object] = OrderedDict()

    @staticmethod
    def key(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def get(self, key: str):
        return self._d.get(key)

    def put(self, key: str, value) -> None:
        if key in self._d:
            self._d.move_to_end(key)
        self._d[key] = value
        while len(self._d) > self.capacity:
            self._d.popitem(last=False)
