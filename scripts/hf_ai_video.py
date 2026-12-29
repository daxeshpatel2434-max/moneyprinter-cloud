#!/usr/bin/env python3
"""Generate prompt-accurate AI video clips via Hugging Face ZeroGPU Spaces.

Supports three AI visual generation strategies:
- ``keyframe_i2v`` (default, highest prompt fidelity):
    1. Generate a prompt-accurate keyframe image via FLUX.1-schnell / SD 3.5 Turbo.
    2. Animate the exact keyframe using Wan 2.2 / Wan 2.1 / LTX-Video Image-to-Video.
    3. Fall back cleanly to smooth 2.5D Ken Burns camera motion if video Spaces quota out.
- ``direct_t2v``:
    Direct Text-to-Video via Wan 2.1 Fast / LTX-Video Distilled.
- ``keyframe_motion``:
    Ultra-accurate AI keyframe + deterministic FFmpeg 2.5D camera motion (exact timing).

Reads optional ``HF_TOKEN`` from environment for higher ZeroGPU quota and fewer
rate limits (free Hugging Face account, no credit card required).
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import random
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_NEGATIVE_PROMPT = (
    "worst quality, low quality, blurry, motion blur, smeared motion, ghosting, "
    "trailing blur, soft focus, out of focus, double vision, frame blending, "
    "jittery, distorted face, face drift, deformed hands, extra fingers, "
    "disappearing jewelry, morphing, warping, inconsistent motion, static picture, "
    "watermark, text, logo, subtitles, signature"
)

ASPECT_DIMENSIONS = {
    "9:16": (576, 1024),
    "16:9": (1024, 576),
    "1:1": (768, 768),
}

FULL_HD_DIMENSIONS = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
}

LTX_DIMENSIONS = {
    "9:16": (512, 704),
    "16:9": (704, 512),
    "1:1": (512, 512),
}


# Set once ZeroGPU says the (shared) daily quota is gone: every other Space draws from it too,
# so trying them only wastes minutes and ends in blurry low-quality fallbacks.
QUOTA_EXHAUSTED = False
_QUOTA_RE = re.compile(r"(\d+(?:\.\d+)?)s requested vs\.? (\d+(?:\.\d+)?)s left", re.I)


def shorter_duration_for_quota(message: str, duration: float, min_duration: float = 2.0) -> float | None:
    """Parse 'You have exceeded your ZeroGPU quota (105s requested vs. 101s left)'.

    Returns a shorter clip length (0.5s steps) that should fit the remaining quota, or None
    when even the shortest clip would not fit.
    """
    m = _QUOTA_RE.search(message or "")
    if not m:
        return None
    requested, left = float(m.group(1)), float(m.group(2))
    if requested <= 0:
        return None
    # GPU seconds scale roughly with clip length; keep a small safety margin.
    new = duration * max(0.0, left - 6.0) / requested
    new = int(new * 2) / 2.0
    if new >= min_duration and new < duration:
        return new
    return None


# True when the most recent generate_scene_clip() ended on plain camera motion instead of AI motion.
LAST_CLIP_USED_FALLBACK = False
AI_CLIPS = 0  # clips with real AI motion (any engine)
STILL_CLIPS = 0  # clips that are only camera motion on a still image
RETRY_HINT = ""  # e.g. "0:32:43" parsed from a ZeroGPU quota message
_RETRY_RE = re.compile(r"try again in\s+([0-9]+:[0-9]{2}:[0-9]{2})", re.I)


def note_retry_hint(message: str) -> None:
    global RETRY_HINT
    m = _RETRY_RE.search(message or "")
    if m:
        RETRY_HINT = m.group(1)


def read_hf_token() -> str | None:
    """Read HF_TOKEN and strip common paste mistakes: quotes, spaces, newlines, 'Bearer ', 'HF_TOKEN='."""
    raw = os.environ.get("HF_TOKEN", "")
    tok = raw.strip().strip("\"'").strip()
    for prefix in ("HF_TOKEN=", "Bearer ", "bearer "):
        if tok.startswith(prefix):
            tok = tok[len(prefix):].strip().strip("\"'").strip()
    if tok != raw.strip() and tok:
        print("Note: cleaned extra characters (quotes/prefix/spaces) from HF_TOKEN.")
    if tok and not tok.startswith("hf_"):
        print(
            f"::warning::HF_TOKEN does not start with 'hf_' (length {len(tok)}). "
            "It looks like a different kind of key; create a Hugging Face token at huggingface.co/settings/tokens."
        )
    return tok or None


def check_hf_token(token: str | None) -> str:
    """Print whether HF_TOKEN is valid (whoami). Returns 'missing' | 'valid' | 'invalid' | 'unknown'."""
    if not token:
        print("::warning::HF_TOKEN is EMPTY, so only the tiny shared anonymous ZeroGPU quota is used.")
        return "missing"
    try:
        req = urllib.request.Request(
            "https://huggingface.co/api/whoami-v2",
            headers={"Authorization": f"Bearer {token}"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        name = info.get("name", "?")
        pro = bool(info.get("isPro"))
        print(f"HF token OK: account={name}, pro={pro} (free accounts get a small daily ZeroGPU quota; PRO gets much more).")
        return "valid"
    except urllib.error.HTTPError as exc:
        if exc.code == 403:
            print("HF token accepted but limited (403 on whoami); continuing - ZeroGPU may still use it.")
            return "valid"
        if exc.code == 401:
            print("::warning::HF_TOKEN is INVALID or expired, so ZeroGPU treats runs as anonymous. Create a new token at huggingface.co/settings/tokens and update the GitHub secret.")
            return "invalid"
        print(f"Warning: HF token check HTTP {exc.code}", file=sys.stderr)
    except Exception as exc:
        print(f"Warning: HF token check failed ({exc})", file=sys.stderr)
    return "unknown"


def resolve_dimensions(aspect: str) -> tuple[int, int]:
    """Return (width, height) dimensions for Wan / FLUX / general video Spaces."""
    return ASPECT_DIMENSIONS.get(aspect, ASPECT_DIMENSIONS["9:16"])


def resolve_ltx_dimensions(aspect: str) -> tuple[int, int]:
    """Return (width, height) dimensions optimized for LTX-Video distilled."""
    return LTX_DIMENSIONS.get(aspect, LTX_DIMENSIONS["9:16"])


def clamp_duration(value: Any, default: float = 5.0) -> float:
    """Keep duration per ZeroGPU clip within safe free limits (2-5 seconds)."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return default
    return max(2.0, min(5.0, seconds))


def clamp_num_clips(value: Any, default: int = 1) -> int:
    """Keep clip count within safe ZeroGPU quota limits (1-12 clips)."""
    try:
        count = int(value)
    except (TypeError, ValueError):
        return default
    return max(1, min(12, count))


def split_scene_prompts(prompt: str, num_clips: int) -> list[str]:
    """Split a prompt on `---` into per-clip prompts, cycling if fewer than num_clips."""
    parts = [p.strip() for p in prompt.split("\n---\n") if p.strip()]
    if len(parts) == 1 and "---" in prompt:
        parts = [p.strip() for p in prompt.split("---") if p.strip()]
    if not parts:
        return [prompt.strip()] * num_clips
    return [parts[i % len(parts)] for i in range(num_clips)]


def build_grounded_visual_prompt(prompt: str, style_hint: str = "") -> str:
    """Normalize a visual prompt so the subject/action stays front-loaded and concrete."""
    cleaned = " ".join((prompt or "").split()).strip()
    if not cleaned:
        return ""
    extras: list[str] = []
    lower = cleaned.lower()
    if style_hint and style_hint.lower() not in lower:
        extras.append(style_hint.strip())
    if "no text" not in lower and "without text" not in lower:
        extras.append("cinematic lighting, sharp focus, realistic motion, no on-screen text")
    if not extras:
        return cleaned
    return f"{cleaned}, {', '.join(extras)}"


def extract_video_path(result: Any) -> str:
    """Extract the local MP4 file path returned by Gradio video endpoints."""
    if isinstance(result, str) and result.strip():
        return result.strip()
    if isinstance(result, dict):
        for key in ("video", "path", "name"):
            val = result.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
            if isinstance(val, dict):
                nested = extract_video_path(val)
                if nested:
                    return nested
    if isinstance(result, (list, tuple)):
        for item in result:
            try:
                found = extract_video_path(item)
            except ValueError:
                continue
            if found:
                return found
    raise ValueError(f"Could not extract video path from Gradio response: {result!r}")


def extract_image_path(result: Any) -> str:
    """Extract the local image file path returned by Gradio image endpoints."""
    if isinstance(result, str) and result.strip():
        return result.strip()
    if isinstance(result, dict):
        for key in ("path", "image", "name", "url"):
            val = result.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
            if isinstance(val, dict):
                try:
                    return extract_image_path(val)
                except ValueError:
                    continue
    if isinstance(result, (list, tuple)):
        for item in result:
            try:
                found = extract_image_path(item)
            except ValueError:
                continue
            if found:
                return found
    raise ValueError(f"Could not extract image path from Gradio response: {result!r}")


def _make_client(space_id: str, hf_token: str | None):
    from gradio_client import Client

    kwargs: dict[str, Any] = {}
    if hf_token:
        params = inspect.signature(Client.__init__).parameters
        if "token" in params:
            kwargs["token"] = hf_token
        elif "hf_token" in params:
            kwargs["hf_token"] = hf_token
    return Client(space_id, **kwargs)


def run_flux_schnell_image(
    *,
    prompt: str,
    width: int,
    height: int,
    hf_token: str | None,
    seed: int,
) -> str:
    """Generate a high-precision keyframe via black-forest-labs/FLUX.1-schnell."""
    client = _make_client("black-forest-labs/FLUX.1-schnell", hf_token)
    print(f"Calling black-forest-labs/FLUX.1-schnell /infer ({width}x{height}, seed={seed})...")
    result = client.predict(
        prompt=prompt,
        seed=seed,
        randomize_seed=False,
        width=width,
        height=height,
        num_inference_steps=4,
        api_name="/infer",
    )
    return extract_image_path(result)


def run_sd35_turbo_image(
    *,
    prompt: str,
    width: int,
    height: int,
    negative_prompt: str,
    hf_token: str | None,
    seed: int,
) -> str:
    """Fallback keyframe generator via stabilityai/stable-diffusion-3.5-large-turbo."""
    client = _make_client("stabilityai/stable-diffusion-3.5-large-turbo", hf_token)
    print(f"Calling stabilityai/stable-diffusion-3.5-large-turbo /infer ({width}x{height}, seed={seed})...")
    result = client.predict(
        prompt=prompt,
        negative_prompt=negative_prompt,
        seed=seed,
        randomize_seed=False,
        width=width,
        height=height,
        guidance_scale=0.0,
        num_inference_steps=4,
        api_name="/infer",
    )
    return extract_image_path(result)


def generate_keyframe_image(
    *,
    prompt: str,
    width: int,
    height: int,
    negative_prompt: str,
    hf_token: str | None,
    seed: int,
    output_path: Path,
) -> Path:
    """Generate a prompt-faithful keyframe image and copy it to output_path."""
    errors: list[str] = []
    attempts = [
        (
            "black-forest-labs/FLUX.1-schnell",
            lambda: run_flux_schnell_image(
                prompt=prompt,
                width=width,
                height=height,
                hf_token=hf_token,
                seed=seed,
            ),
        ),
        (
            "stabilityai/stable-diffusion-3.5-large-turbo",
            lambda: run_sd35_turbo_image(
                prompt=prompt,
                width=width,
                height=height,
                negative_prompt=negative_prompt,
                hf_token=hf_token,
                seed=seed,
            ),
        ),
    ]
    for label, fn in attempts:
        try:
            img_src = fn()
            if img_src and Path(img_src).is_file():
                output_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img_src, output_path)
                return output_path
            errors.append(f"{label} returned missing image: {img_src!r}")
        except Exception as exc:
            msg = f"{label} failed: {exc}"
            print(f"Warning: {msg}", file=sys.stderr)
            errors.append(msg)

    raise RuntimeError("All keyframe image Spaces failed:\n" + "\n".join(f"  - {e}" for e in errors))


def run_wan22_i2v(
    *,
    prompt: str,
    width: int,
    height: int,
    duration: float,
    negative_prompt: str,
    input_image: Path | None,
    hf_token: str | None,
    seed: int,
) -> str:
    if input_image is None:
        raise ValueError("Wan 2.2 Space requires an input image.")
    from gradio_client import handle_file

    client = _make_client("zerogpu-aoti/wan2-2-fp8da-aoti-faster", hf_token)
    print(f"Calling zerogpu-aoti/wan2-2-fp8da-aoti-faster /generate_video ({duration:.1f}s, steps=6, seed={seed})...")
    result = client.predict(
        input_image=handle_file(str(input_image)),
        prompt=prompt,
        steps=6,
        negative_prompt=negative_prompt,
        duration_seconds=duration,
        guidance_scale=1,
        guidance_scale_2=1,
        seed=seed,
        randomize_seed=False,
        api_name="/generate_video",
    )
    return extract_video_path(result)


def run_ltx_video(
    *,
    prompt: str,
    width: int,
    height: int,
    duration: float,
    negative_prompt: str,
    input_image: Path | None,
    hf_token: str | None,
    seed: int,
) -> str:
    from gradio_client import handle_file

    if width < height:
        ltx_w, ltx_h = LTX_DIMENSIONS["9:16"]
    elif width > height:
        ltx_w, ltx_h = LTX_DIMENSIONS["16:9"]
    else:
        ltx_w, ltx_h = LTX_DIMENSIONS["1:1"]

    client = _make_client("Lightricks/ltx-video-distilled", hf_token)
    if input_image is not None:
        print(f"Calling Lightricks/ltx-video-distilled /image_to_video ({ltx_w}x{ltx_h}, {duration:.1f}s, seed={seed})...")
        result = client.predict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            input_image_filepath=handle_file(str(input_image)),
            input_video_filepath="",
            height_ui=ltx_h,
            width_ui=ltx_w,
            mode="image-to-video",
            duration_ui=duration,
            ui_frames_to_use=9,
            seed_ui=seed,
            randomize_seed=False,
            ui_guidance_scale=1,
            improve_texture_flag=True,
            api_name="/image_to_video",
        )
    else:
        print(f"Calling Lightricks/ltx-video-distilled /text_to_video ({ltx_w}x{ltx_h}, {duration:.1f}s, seed={seed})...")
        result = client.predict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            input_image_filepath="",
            input_video_filepath="",
            height_ui=ltx_h,
            width_ui=ltx_w,
            mode="text-to-video",
            duration_ui=duration,
            ui_frames_to_use=9,
            seed_ui=seed,
            randomize_seed=False,
            ui_guidance_scale=1,
            improve_texture_flag=True,
            api_name="/text_to_video",
        )
    return extract_video_path(result)


def run_wan_fallback(
    *,
    prompt: str,
    width: int,
    height: int,
    duration: float,
    negative_prompt: str,
    input_image: Path | None,
    hf_token: str | None,
    seed: int,
) -> str:
    from gradio_client import handle_file

    client = _make_client("multimodalart/wan2-1-fast", hf_token)
    image_arg = handle_file(str(input_image)) if input_image is not None else None
    print(f"Calling multimodalart/wan2-1-fast /generate_video ({width}x{height}, {duration:.1f}s, steps=6, seed={seed})...")
    result = client.predict(
        input_image=image_arg,
        prompt=prompt,
        height=height,
        width=width,
        negative_prompt=negative_prompt,
        duration_seconds=duration,
        guidance_scale=1.0,
        steps=6,
        seed=seed,
        randomize_seed=False,
        api_name="/generate_video",
    )
    return extract_video_path(result)


def run_animatelcm_svd(
    *,
    prompt: str,
    width: int,
    height: int,
    duration: float,
    negative_prompt: str,
    input_image: Path | None,
    hf_token: str | None,
    seed: int,
) -> str:
    """Last-resort real-motion I2V (no text prompt) when Wan quota is exhausted."""
    if input_image is None:
        raise ValueError("AnimateLCM-SVD requires an input image.")
    from gradio_client import handle_file

    client = _make_client("wangfuyun/AnimateLCM-SVD", hf_token)
    print(f"Calling wangfuyun/AnimateLCM-SVD /video ({width}x{height}, seed={seed})...")
    result = client.predict(
        handle_file(str(input_image)),
        seed,
        False,
        127,
        8,
        1.2,
        1.0,
        width,
        height,
        4,
        api_name="/video",
    )
    return extract_video_path(result)


def select_provider_chain(has_input_image: bool) -> list[tuple[str, Any]]:
    """Prefer Wan 2.2 for Image-to-Video (much higher face/UGC/keyframe quality)."""
    if has_input_image:
        return [
            ("zerogpu-aoti/wan2-2-fp8da-aoti-faster", run_wan22_i2v),
            ("multimodalart/wan2-1-fast", run_wan_fallback),
            ("Lightricks/ltx-video-distilled", run_ltx_video),
            *(
                [("wangfuyun/AnimateLCM-SVD", run_animatelcm_svd)]
                if os.environ.get("HF_ALLOW_SVD", "").strip() == "1"
                else []
            ),
        ]
    return [
        ("multimodalart/wan2-1-fast", run_wan_fallback),
        ("Lightricks/ltx-video-distilled", run_ltx_video),
    ]


def resolve_input_image(repo_root: Path, filename: str) -> Path | None:
    clean = Path(filename.strip()).name if filename and filename.strip() else ""
    if not clean:
        return None
    ugc_dir = (repo_root / "assets" / "ugc").resolve()
    candidate = (ugc_dir / clean).resolve()
    if candidate.parent != ugc_dir:
        raise ValueError(f"Unsafe image path rejected: {filename}")
    if not candidate.is_file():
        raise FileNotFoundError(f"Input UGC image not found: {candidate}")
    return candidate


def render_ken_burns_clip(
    image_path: Path,
    output_path: Path,
    duration: float,
    width: int,
    height: int,
    motion: str = "zoom_in",
    fps: int = 24,
) -> Path:
    """Animate a still keyframe into a smooth exact-duration MP4 clip via FFmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for keyframe motion rendering, but was not found on PATH.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames = max(24, int(round(max(0.5, duration) * fps)))
    motion_norm = (motion or "zoom_in").strip().lower()
    if motion_norm == "auto":
        motion_norm = "zoom_in"

    # Supersample to 2x before zoompan so sub-pixel pans/zooms never jitter.
    up_w = width * 2
    up_h = height * 2

    if motion_norm == "static":
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},fps={fps},format=yuv420p"
        )
        cmd = [
            ffmpeg, "-y", "-loop", "1", "-t", f"{duration:.3f}",
            "-i", str(image_path), "-vf", vf,
            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
            "-movflags", "+faststart", str(output_path),
        ]
    else:
        if motion_norm == "zoom_out":
            z_expr = "max(1.0,1.14-0.14*on/max(1,duration-1))"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        elif motion_norm == "pan_left":
            z_expr = "1.12"
            x_expr = "(iw-iw/zoom)*(1-on/max(1,duration-1))"
            y_expr = "ih/2-(ih/zoom/2)"
        elif motion_norm == "pan_right":
            z_expr = "1.12"
            x_expr = "(iw-iw/zoom)*(on/max(1,duration-1))"
            y_expr = "ih/2-(ih/zoom/2)"
        else:  # zoom_in
            z_expr = "min(1.14,1.0+0.14*on/max(1,duration-1))"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"

        vf = (
            f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,"
            f"crop={up_w}:{up_h},"
            f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':"
            f"d={frames}:s={width}x{height}:fps={fps},"
            f"trim=duration={duration:.3f},setpts=PTS-STARTPTS,format=yuv420p"
        )
        cmd = [
            ffmpeg, "-y", "-i", str(image_path), "-vf", vf,
            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
            "-movflags", "+faststart", str(output_path),
        ]

    subprocess.run(cmd, check=True)
    return output_path


def merge_clips_ffmpeg(clip_paths: list[Path], output_file: Path, width: int, height: int) -> None:
    """Normalize and concatenate multiple MP4 clips cleanly using FFmpeg."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if len(clip_paths) == 1:
        shutil.copy2(clip_paths[0], output_file)
        return

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to merge multiple clips, but was not found on PATH.")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        norm_paths: list[Path] = []
        for idx, clip in enumerate(clip_paths, start=1):
            norm = tmp / f"norm_{idx}.mp4"
            vf = (
                f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},fps=24,format=yuv420p"
            )
            cmd = [
                ffmpeg,
                "-y",
                "-i",
                str(clip),
                "-vf",
                vf,
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-movflags",
                "+faststart",
                str(norm),
            ]
            subprocess.run(cmd, check=True)
            norm_paths.append(norm)

        concat_file = tmp / "concat.txt"
        concat_file.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in norm_paths) + "\n",
            encoding="utf-8",
        )
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_file),
        ]
        subprocess.run(cmd, check=True)


def resolve_full_hd_dimensions(aspect: str) -> tuple[int, int]:
    """Return crisp Full HD (width, height) dimensions without frame-blending."""
    return FULL_HD_DIMENSIONS.get(aspect, FULL_HD_DIMENSIONS["9:16"])


def upscale_sharpen_1080p(input_file: Path, output_file: Path, aspect: str) -> bool:
    """Upscale video to crisp Full HD using Lanczos + subtle unsharp (zero optical-flow blur)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("::warning::ffmpeg not found; skipping 1080p sharpen step.", file=sys.stderr)
        return False

    target_w, target_h = resolve_full_hd_dimensions(aspect)
    vf = (
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={target_w}:{target_h},"
        f"unsharp=3:3:0.5:3:3:0.0,"
        f"format=yuv420p"
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(output_file.parent), suffix=".mp4", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(input_file),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "17",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]
        subprocess.run(cmd, check=True)
        shutil.move(str(tmp_path), str(output_file))
        print(f"Sharpened and upscaled cleanly to {target_w}x{target_h} (zero frame-blending).")
        return True
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def generate_single_clip(
    *,
    prompt: str,
    width: int,
    height: int,
    duration: float,
    negative_prompt: str,
    input_image: Path | None,
    hf_token: str | None,
    seed: int,
) -> Path:
    global QUOTA_EXHAUSTED
    if QUOTA_EXHAUSTED:
        raise RuntimeError("ZeroGPU quota already exhausted in this run; skipping remaining Spaces.")
    errors: list[str] = []
    for label, runner in select_provider_chain(input_image is not None):
        attempt_duration = duration
        for attempt in range(2):
            try:
                video_src = runner(
                    prompt=prompt,
                    width=width,
                    height=height,
                    duration=attempt_duration,
                    negative_prompt=negative_prompt,
                    input_image=input_image,
                    hf_token=hf_token,
                    seed=seed,
                )
                if video_src and Path(video_src).is_file():
                    return Path(video_src)
                errors.append(f"{label} returned missing file: {video_src!r}")
                break
            except Exception as exc:
                text = str(exc)
                msg = f"{label} failed: {exc}"
                print(f"Warning: {msg}", file=sys.stderr)
                errors.append(msg)
                if "exceeded your zerogpu quota" in text.lower():
                    shorter = shorter_duration_for_quota(text, attempt_duration) if attempt == 0 else None
                    if shorter is not None:
                        print(
                            f"::warning::ZeroGPU quota is low; retrying {label} with a shorter {shorter:.1f}s clip "
                            f"(instead of {attempt_duration:.1f}s)."
                        )
                        attempt_duration = shorter
                        continue
                    QUOTA_EXHAUSTED = True
                    print(
                        "::warning::Hugging Face ZeroGPU daily quota is used up. Remaining clips cannot be generated by AI "
                        "until it resets (about 24h) - add a valid HF_TOKEN secret for a bigger quota."
                    )
                    raise RuntimeError("ZeroGPU quota exhausted:\n" + "\n".join(f"  - {e}" for e in errors))
                break

    raise RuntimeError(
        "All Hugging Face ZeroGPU video Spaces failed:\n" + "\n".join(f"  - {e}" for e in errors)
    )


def generate_scene_clip(
    *,
    prompt: str,
    width: int,
    height: int,
    duration: float,
    negative_prompt: str,
    input_image: Path | None,
    hf_token: str | None,
    seed: int,
    ai_mode: str = "keyframe_i2v",
    camera_motion: str = "zoom_in",
    work_dir: Path,
    output_path: Path,
    fallback_image: Path | None = None,
) -> Path:
    """Generate a prompt-grounded AI video clip using the requested strategy.

    Strategies:
    - ``keyframe_i2v``: FLUX.1-schnell keyframe -> Wan 2.2 I2V -> Ken Burns fallback.
    - ``keyframe_motion``: FLUX.1-schnell keyframe -> smooth FFmpeg Ken Burns motion.
    - ``direct_t2v``: Direct Wan 2.1 / LTX Text-to-Video (falls back to keyframe if T2V fails).
    """
    global LAST_CLIP_USED_FALLBACK, AI_CLIPS, STILL_CLIPS
    LAST_CLIP_USED_FALLBACK = False
    grounded_prompt = build_grounded_visual_prompt(prompt)
    mode = (ai_mode or "keyframe_i2v").strip().lower()
    if mode not in {"keyframe_i2v", "keyframe_motion", "direct_t2v"}:
        mode = "keyframe_i2v"

    if mode == "direct_t2v" and input_image is None:
        try:
            src = generate_single_clip(
                prompt=grounded_prompt,
                width=width,
                height=height,
                duration=clamp_duration(duration),
                negative_prompt=negative_prompt,
                input_image=None,
                hf_token=hf_token,
                seed=seed,
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, output_path)
            return output_path
        except Exception as exc:
            print(
                f"Warning: direct_t2v failed ({exc}); falling back to keyframe_i2v for prompt accuracy.",
                file=sys.stderr,
            )
            mode = "keyframe_i2v"

    keyframe_path = input_image
    if keyframe_path is None:
        keyframe_path = work_dir / f"keyframe_{seed}.png"
        try:
            generate_keyframe_image(
                prompt=grounded_prompt,
                width=width,
                height=height,
                negative_prompt=negative_prompt,
                hf_token=hf_token,
                seed=seed,
                output_path=keyframe_path,
            )
        except Exception as exc:
            if fallback_image is None or not Path(fallback_image).is_file():
                raise
            LAST_CLIP_USED_FALLBACK = True
            print(
                "::warning::Keyframe image generation failed (free quota?); reusing the previous scene's last frame "
                "with camera motion for this scene instead of crashing."
            )
            print(f"Warning: keyframe failed: {exc}", file=sys.stderr)
            return render_ken_burns_clip(
                image_path=Path(fallback_image),
                output_path=output_path,
                duration=max(1.0, float(duration)),
                width=width,
                height=height,
                motion=camera_motion,
            )

    if mode == "keyframe_motion":
        return render_ken_burns_clip(
            image_path=keyframe_path,
            output_path=output_path,
            duration=max(1.0, float(duration)),
            width=width,
            height=height,
            motion=camera_motion,
        )

    # keyframe_i2v: animate the exact keyframe with Wan 2.2 / Wan 2.1 / LTX I2V
    try:
        src = generate_single_clip(
            prompt=grounded_prompt,
            width=width,
            height=height,
            duration=clamp_duration(duration),
            negative_prompt=negative_prompt,
            input_image=keyframe_path,
            hf_token=hf_token,
            seed=seed,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, output_path)
        AI_CLIPS += 1
        return output_path
    except Exception as exc:
        note_retry_hint(str(exc))
        print(
            f"Warning: I2V Spaces unavailable ({exc}); animating exact AI keyframe with smooth camera motion.",
            file=sys.stderr,
        )
        LAST_CLIP_USED_FALLBACK = True
        STILL_CLIPS += 1
        print(
            "::warning::AI video quota/Space failed, so this clip is ONLY camera motion on a still image "
            "(Ken Burns). Set HF_TOKEN secret and retry later for real AI motion."
        )
        return render_ken_burns_clip(
            image_path=keyframe_path,
            output_path=output_path,
            duration=max(1.0, float(duration)),
            width=width,
            height=height,
            motion=camera_motion,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate prompt-accurate AI video clips via Hugging Face ZeroGPU and merge them."
    )
    parser.add_argument("--prompt", required=True, help="Exact scene prompt (use --- to separate scenes)")
    parser.add_argument("--aspect", choices=["9:16", "16:9", "1:1"], default="9:16")
    parser.add_argument("--duration", default="5", help="Duration per clip in seconds (2-5)")
    parser.add_argument("--num-clips", default="1", help="Number of clips to generate and merge (1-12)")
    parser.add_argument("--ai-mode", choices=["keyframe_i2v", "direct_t2v", "keyframe_motion"], default="keyframe_i2v")
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--input-image", default="", help="Optional filename inside assets/ugc/")
    parser.add_argument("--sharpen-1080p", action="store_true", help="Upscale output to crisp 1080p with Lanczos + unsharp (no frame-blending)")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-file", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    prompt = args.prompt.strip()
    if not prompt:
        print("Error: --prompt cannot be empty.", file=sys.stderr)
        return 1

    width, height = resolve_dimensions(args.aspect)
    duration = clamp_duration(args.duration)
    num_clips = clamp_num_clips(args.num_clips)
    hf_token = read_hf_token()
    check_hf_token(hf_token)
    input_image = resolve_input_image(args.repo_root.resolve(), args.input_image)
    scene_prompts = split_scene_prompts(prompt, num_clips)

    print(f"Generating {num_clips} clip(s) x {duration:.1f}s ({width}x{height}, mode={args.ai_mode})...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        saved_clips: list[Path] = []
        base_seed = random.randint(1, 999999)
        for idx, scene_prompt in enumerate(scene_prompts, start=1):
            seed = base_seed + idx * 17
            print(f"\n--- Clip {idx}/{num_clips} (seed={seed}) ---")
            print(f"Prompt: {scene_prompt[:140]}")
            local_clip = tmp / f"clip_{idx}.mp4"
            try:
                generate_scene_clip(
                    prompt=scene_prompt,
                    width=width,
                    height=height,
                    duration=duration,
                    negative_prompt=args.negative_prompt,
                    input_image=input_image,
                    hf_token=hf_token,
                    seed=seed,
                    ai_mode=args.ai_mode,
                    work_dir=tmp,
                    output_path=local_clip,
                )
            except Exception as exc:
                if saved_clips:
                    print(
                        f"Warning: Clip {idx} failed ({exc}); merging {len(saved_clips)} completed clip(s) instead.",
                        file=sys.stderr,
                    )
                    break
                print(f"Error: {exc}", file=sys.stderr)
                return 1

            saved_clips.append(local_clip)
            print(f"Saved clip {idx}: {local_clip.stat().st_size / (1024 * 1024):.2f} MB")

        merge_clips_ffmpeg(saved_clips, args.output_file, width, height)
        if args.sharpen_1080p:
            upscale_sharpen_1080p(args.output_file, args.output_file, args.aspect)

    size_mb = args.output_file.stat().st_size / (1024 * 1024)
    print(f"\nMerged final AI video: {args.output_file} ({len(saved_clips)} clip(s), {size_mb:.2f} MB)")

    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as fh:
            fh.write(f"video_path={args.output_file.resolve()}\n")
            fh.write(f"video_size_mb={size_mb:.2f}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
