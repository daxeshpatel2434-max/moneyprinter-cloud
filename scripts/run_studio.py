#!/usr/bin/env python3
"""Run kaggle/studio/pipeline.py on Kaggle with settings from env vars; download results into ./output."""
import base64
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

from kaggle_video import _kaggle, parse_status, push_kernel

ROOT = Path(__file__).resolve().parent.parent
SLUG = "ai-studio"
FIELDS = ("mode", "prompt", "prompt2", "motion", "motion2", "aspect", "seed", "quality")


def build_config(env) -> dict:
    cfg = {k: env.get(f"STUDIO_{k.upper()}", "").strip() for k in FIELDS}
    cfg["mode"] = cfg["mode"] or "generate"
    repo = env.get("GITHUB_REPOSITORY", "")
    photo = env.get("STUDIO_PHOTO", "").strip()
    if photo:
        if not re.fullmatch(r"[A-Za-z0-9._-]+\.(jpg|jpeg|png|webp)", photo, re.IGNORECASE):
            raise SystemExit(f"Photo must be a jpg, png or webp file name from assets/ugc/: {photo}")
        cfg["photo_url"] = f"https://raw.githubusercontent.com/{repo}/{env['GITHUB_SHA']}/assets/ugc/{photo}"
    if cfg["mode"] == "upscale":
        tag = env.get("STUDIO_TAG", "").strip()
        name = env.get("STUDIO_FILE", "").strip()
        if name:
            if not re.fullmatch(r"ad-\d+\.mp4", name):
                raise SystemExit(f"Upload name must look like ad-123.mp4: {name!r}")
            cfg["video_url"] = f"https://raw.githubusercontent.com/{repo}/{env['GITHUB_SHA']}/assets/ugc/{name}"
            return cfg
        if not re.fullmatch(r"studio-\d+", tag):
            raise SystemExit(f"Upscale needs a release tag like studio-3, got: {tag!r}")
        cfg["video_url"] = f"https://github.com/{repo}/releases/download/{tag}/video.mp4"
    return cfg


def main() -> int:
    user = os.environ["KAGGLE_USERNAME"].strip()
    cfg = build_config(os.environ)
    blob = base64.b64encode(json.dumps(cfg).encode()).decode()
    source = (ROOT / "kaggle" / "studio" / "pipeline.py").read_text(encoding="utf-8")
    kdir = Path(tempfile.mkdtemp())
    (kdir / "kernel.py").write_text(source.replace('CONFIG = ""', f'CONFIG = "{blob}"', 1), encoding="utf-8")
    (kdir / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{SLUG}", "title": SLUG, "code_file": "kernel.py", "language": "python",
        "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
    }))
    push_kernel(kdir)

    ref, last, deadline = f"{user}/{SLUG}", "", time.time() + 320 * 60
    time.sleep(30)
    while time.time() < deadline:
        st = _kaggle("kernels", "status", ref, timeout=60)
        status = parse_status(st.stdout + st.stderr)
        if status != last:
            print(f"Kaggle: {status}", flush=True)
            last = status
        if status in {"complete", "error", "cancelled"}:
            break
        time.sleep(30)

    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    _kaggle("kernels", "output", ref, "-p", str(out), timeout=1800)
    for log in out.glob("*.log"):
        print(log.read_text(errors="ignore")[-8000:])
    wanted = "video_4k.mp4" if cfg["mode"] == "upscale" else "video.mp4"
    return 0 if last == "complete" and (out / wanted).exists() else 1


if __name__ == "__main__":
    sys.exit(main())
