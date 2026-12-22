#!/usr/bin/env python3
"""Premium AI video via fal.ai (Kling by default). Paid, needs the FAL_KEY secret.

Kling 2.5 Turbo Pro supports native 5s or 10s clips, so a 10s reel is ONE real clip
instead of two stitched ones. Endpoints can be overridden with FAL_I2V_MODEL / FAL_T2V_MODEL.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Callable

DEFAULT_I2V = "fal-ai/kling-video/v2.5-turbo/pro/image-to-video"
DEFAULT_T2V = "fal-ai/kling-video/v2.5-turbo/pro/text-to-video"
DEFAULT_NEGATIVE = "blur, distort, low quality, watermark, text, extra fingers, deformed face"


def pick_clip_seconds(remaining: float) -> str:
    """Kling accepts '5' or '10'."""
    return "10" if remaining > 5.2 else "5"


def split_into_segments(duration: float) -> list[str]:
    """Segment lengths ('5'/'10') that cover `duration` seconds, longest first."""
    out: list[str] = []
    remaining = max(0.5, duration)
    while remaining > 0.2:
        seg = pick_clip_seconds(remaining)
        out.append(seg)
        remaining -= float(seg)
    return out


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "moneyprinter-cloud"})
    with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as fh:
        shutil.copyfileobj(resp, fh)


def _last_frame(video: Path, out: Path) -> Path | None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    r = subprocess.run(
        [ffmpeg, "-y", "-sseof", "-0.12", "-i", str(video), "-frames:v", "1", "-q:v", "2", str(out)],
        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return out if r.returncode == 0 and out.is_file() and out.stat().st_size > 0 else None


def fal_clip(
    *,
    prompt: str,
    image_path: Path | None,
    seconds: str,
    aspect: str,
    negative_prompt: str,
    dest: Path,
) -> Path:
    """One fal.ai Kling generation (image-to-video when an image is given, else text-to-video)."""
    if not os.environ.get("FAL_KEY", "").strip():
        raise RuntimeError("FAL_KEY secret is not set.")
    import fal_client  # pip install fal-client

    if image_path is not None:
        endpoint = os.environ.get("FAL_I2V_MODEL", DEFAULT_I2V)
        args = {
            "prompt": prompt,
            "image_url": fal_client.upload_file(str(image_path)),
            "duration": seconds,
            "negative_prompt": negative_prompt or DEFAULT_NEGATIVE,
        }
    else:
        endpoint = os.environ.get("FAL_T2V_MODEL", DEFAULT_T2V)
        args = {
            "prompt": prompt,
            "duration": seconds,
            "aspect_ratio": aspect if aspect in {"9:16", "16:9", "1:1"} else "9:16",
            "negative_prompt": negative_prompt or DEFAULT_NEGATIVE,
        }
    print(f"Calling fal.ai {endpoint} ({seconds}s, {'I2V' if image_path else 'T2V'})...")
    result = fal_client.subscribe(endpoint, arguments=args)
    url = ((result or {}).get("video") or {}).get("url")
    if not url:
        raise RuntimeError(f"fal.ai returned no video url: {str(result)[:200]}")
    _download(url, dest)
    return dest


def generate_premium_scene(
    *,
    prompt: str,
    first_image: Path | None,
    duration: float,
    aspect: str,
    negative_prompt: str,
    work_dir: Path,
    output_path: Path,
    width: int,
    height: int,
    merge: Callable[[list[Path], Path, int, int], None],
) -> Path:
    """Generate a scene of `duration` seconds from 5s/10s Kling segments (chained by last frame)."""
    segments = split_into_segments(duration)
    clips: list[Path] = []
    image = first_image
    for i, seconds in enumerate(segments):
        seg = work_dir / f"{output_path.stem}_kling{i + 1}.mp4"
        seg_prompt = prompt if i == 0 else f"{prompt} Continue the same action smoothly from the previous shot."
        fal_clip(
            prompt=seg_prompt, image_path=image, seconds=seconds, aspect=aspect,
            negative_prompt=negative_prompt, dest=seg,
        )
        clips.append(seg)
        if i < len(segments) - 1:
            image = _last_frame(seg, work_dir / f"{output_path.stem}_kling{i + 1}_last.jpg")
            if image is None:
                break
    merge(clips, output_path, width, height)
    return output_path


if __name__ == "__main__":
    print("premium_video is a library; run scripts/flow_director.py with video_engine=premium.", file=sys.stderr)
