#!/usr/bin/env python3
"""Push kaggle/flux_wan_4k/pipeline.py to Kaggle, wait, and download the videos into ./output."""
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from kaggle_video import _kaggle, push_kernel, wait_for_kernel

ROOT = Path(__file__).resolve().parent.parent
SLUG = "flux-wan-4k"
MAX_WAIT_MIN = int(os.environ.get("KAGGLE_MAX_WAIT_MIN", "90"))
QUEUE_TIMEOUT_MIN = int(os.environ.get("KAGGLE_QUEUE_TIMEOUT_MIN", "30"))


def main() -> int:
    user = os.environ["KAGGLE_USERNAME"].strip()
    kdir = Path(tempfile.mkdtemp())
    source = (ROOT / "kaggle" / "flux_wan_4k" / "pipeline.py").read_text(encoding="utf-8")
    given = {"photo_prompt": os.environ.get("PHOTO_PROMPT", "").strip(), "aspect": os.environ.get("ASPECT", "").strip()}
    photo = os.environ.get("REF_PHOTO", "").strip()
    if photo:
        if not re.fullmatch(r"[A-Za-z0-9._-]+\.(jpg|jpeg|png|webp)", photo, re.IGNORECASE):
            raise SystemExit(f"Reference photo must be a jpg, png or webp file name from assets/ugc/, got: {photo}")
        if not (ROOT / "assets" / "ugc" / photo).is_file():
            raise SystemExit(f"Reference photo not found in assets/ugc/: {photo}")
        given["photo_url"] = (f"https://raw.githubusercontent.com/{os.environ['GITHUB_REPOSITORY']}/"
                              f"{os.environ['GITHUB_SHA']}/assets/ugc/{photo}")
        given["motion"] = os.environ.get("MOTION", "").strip() or "push_in"
    if any(given.values()):
        blob = base64.b64encode(json.dumps(given).encode()).decode()
        source = source.replace('OVERRIDES = ""', f'OVERRIDES = "{blob}"', 1)
    (kdir / "kernel.py").write_text(source, encoding="utf-8")
    (kdir / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{SLUG}", "title": SLUG, "code_file": "kernel.py", "language": "python",
        "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
    }))
    push_kernel(kdir)

    ref = f"{user}/{SLUG}"
    last, saw_running, timed_out_reason = wait_for_kernel(
        ref, max_wait_min=MAX_WAIT_MIN, queue_timeout_min=QUEUE_TIMEOUT_MIN
    )
    if timed_out_reason:
        print(f"::error::{timed_out_reason}", flush=True)

    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    if last in {"complete", "error", "cancelled"} or saw_running:
        try:
            _kaggle("kernels", "output", ref, "-p", str(out), timeout=900)
        except subprocess.TimeoutExpired:
            print("::warning::Downloading Kaggle output timed out after 15 minutes.", flush=True)
    for log in out.glob("*.log"):
        print(log.read_text(errors="ignore")[-6000:])
    return 0 if last == "complete" and (out / "video_4k.mp4").exists() else 1


if __name__ == "__main__":
    sys.exit(main())
