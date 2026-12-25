#!/usr/bin/env python3
"""Push kaggle/flux_wan_4k/pipeline.py to Kaggle, wait, and download the videos into ./output."""
import base64
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

from kaggle_video import _kaggle, parse_status, push_kernel

ROOT = Path(__file__).resolve().parent.parent
SLUG = "flux-wan-4k"


def main() -> int:
    user = os.environ["KAGGLE_USERNAME"].strip()
    kdir = Path(tempfile.mkdtemp())
    source = (ROOT / "kaggle" / "flux_wan_4k" / "pipeline.py").read_text(encoding="utf-8")
    given = {"photo_prompt": os.environ.get("PHOTO_PROMPT", "").strip(), "aspect": os.environ.get("ASPECT", "").strip()}
    photo = os.environ.get("REF_PHOTO", "").strip()
    if photo:
        if not re.fullmatch(r"[A-Za-z0-9._-]+\.(jpg|jpeg|png|webp)", photo, re.IGNORECASE):
            raise SystemExit(f"Reference photo must be a jpg, png or webp file name from assets/ugc/, got: {photo}")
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

    ref, last, deadline = f"{user}/{SLUG}", "", time.time() + 300 * 60
    time.sleep(30)
    while time.time() < deadline:
        st = _kaggle("kernels", "status", ref, timeout=60)
        status = parse_status(st.stdout + st.stderr)
        if status != last:
            print(f"Kaggle: {status}", flush=True)
            last = status
        if status in {"complete", "error", "cancelled"}:
            break
        time.sleep(60)

    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    _kaggle("kernels", "output", ref, "-p", str(out), timeout=1800)
    for log in out.glob("*.log"):
        print(log.read_text(errors="ignore")[-6000:])
    return 0 if last == "complete" and (out / "video_4k.mp4").exists() else 1


if __name__ == "__main__":
    sys.exit(main())
