#!/usr/bin/env python3
"""Run video generation on Kaggle's free GPU (T4) from GitHub Actions.

Flow: write kernel dir -> `kaggle kernels push` -> poll status -> `kaggle kernels output`.
Needs KAGGLE_USERNAME and KAGGLE_KEY secrets and a phone-verified Kaggle account (GPU + internet).
Any failure just returns fewer clips; the caller falls back to the Hugging Face chain.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SLUG = "moneyprinter-gpu-worker"
WORKER = Path(__file__).resolve().parent.parent / "kaggle" / "kernel_worker.py"
RESOLUTIONS = {"9:16": (512, 896), "16:9": (896, 512), "1:1": (640, 640)}


def encode_image_for_kaggle(img_path: Path, *, width: int = 512, height: int = 896, max_bytes: int = 120_000) -> str:
    """Resize and JPEG-compress a reference frame so embedded jobs stay well under Kaggle's 1 MB kernel limit."""
    raw = img_path.read_bytes()
    try:
        import io
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im = ImageOps.fit(im, (width, height), method=Image.Resampling.LANCZOS)
            for quality in (82, 72, 62, 52, 42):
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=quality, optimize=True)
                data = buf.getvalue()
                if len(data) <= max_bytes:
                    return base64.b64encode(data).decode("ascii")
            return base64.b64encode(data).decode("ascii")
    except Exception:
        return base64.b64encode(raw).decode("ascii")


def build_job_payload(jobs: list[dict[str, Any]], *, model: str, aspect: str) -> dict[str, Any]:
    width, height = RESOLUTIONS.get(aspect, RESOLUTIONS["9:16"])
    return {"model": model, "width": width, "height": height, "jobs": jobs}


def render_kernel_source(payload: dict[str, Any]) -> str:
    b64 = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    return WORKER.read_text(encoding="utf-8").replace("__JOBS_B64__", b64)


def kernel_metadata(username: str) -> dict[str, Any]:
    return {
        "id": f"{username}/{SLUG}",
        "title": SLUG,
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }


def parse_status(text: str) -> str:
    """Return 'running' | 'complete' | 'error' | 'cancelled' | 'queued' from `kaggle kernels status` output."""
    low = (text or "").lower()
    if "complete" in low:
        return "complete"
    if "error" in low or "failed" in low:
        return "error"
    if "cancel" in low:
        return "cancelled"
    if "running" in low:
        return "running"
    return "queued"


def _kaggle(*args: str, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout, check=False)


PUSH_ATTEMPTS: list[list[str]] = [
    ["--accelerator", "NvidiaTeslaT4"],  # kaggle CLI 2.x: GPU must be requested explicitly
    [],  # older CLI / servers that only read enable_gpu from the metadata
]

PHONE_HINT = (
    "Kaggle only allows GPU + internet for phone-verified accounts. Check "
    "https://www.kaggle.com/settings -> Phone Verification, then re-run."
)


def _python_push_detail(kdir: Path) -> str:
    """The CLI hides the 400 body; call the Python API once to capture the server's reason."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        api.kernels_push(str(kdir), None, "NvidiaTeslaT4")
        return ""
    except BaseException as exc:  # noqa: BLE001 - diagnostic only (authenticate() may sys.exit)
        resp = getattr(exc, "response", None)
        body = ""
        if resp is not None:
            try:
                body = (resp.text or "")[:800]
            except Exception:  # noqa: BLE001
                body = ""
        return f"{type(exc).__name__}: {str(exc)[:300]} {body}".strip()


def push_kernel(kdir: Path) -> subprocess.CompletedProcess:
    """Push the kernel, trying GPU-accelerator variants; raise with the full server message."""
    errors: list[str] = []
    for extra in PUSH_ATTEMPTS:
        push = _kaggle("kernels", "push", "-p", str(kdir), *extra)
        text = (push.stdout.strip() + "\n" + push.stderr.strip()).strip()
        print(text[:600])
        if push.returncode == 0:
            low = text.lower()
            if "kernel push error" not in low and "400 client error" not in low and "403 client error" not in low:
                return push
        errors.append(f"[{' '.join(extra) or 'plain'}] {text[:500]}")
    detail = _python_push_detail(kdir)
    if detail:
        errors.append(f"[python-api] {detail}")
    raise RuntimeError("kaggle kernels push failed. " + PHONE_HINT + " Details: " + " | ".join(errors))


def run_kaggle_jobs(
    jobs: list[dict[str, Any]],
    work_dir: Path,
    *,
    model: str = "ltx",
    aspect: str = "9:16",
    timeout_min: int = 75,
) -> dict[int, Path]:
    """Returns {scene_index: clip_path} for every job the kernel finished."""
    username = os.environ.get("KAGGLE_USERNAME", "").strip()
    if not username or not os.environ.get("KAGGLE_KEY", "").strip():
        raise RuntimeError("KAGGLE_USERNAME / KAGGLE_KEY secrets are not set.")
    if not shutil.which("kaggle"):
        raise RuntimeError("kaggle CLI is not installed (pip install kaggle).")
    if not jobs:
        return {}

    kdir = work_dir / "kaggle_kernel"
    if kdir.exists():
        shutil.rmtree(kdir)
    kdir.mkdir(parents=True)
    source = render_kernel_source(build_job_payload(jobs, model=model, aspect=aspect))
    size_bytes = len(source.encode("utf-8"))
    print(f"Kaggle kernel source size: {size_bytes / 1024:.1f} KB (limit: 1024 KB)")
    if size_bytes >= 980_000:
        raise RuntimeError(f"Kaggle kernel source too large ({size_bytes} bytes >= 980000); compress reference images further.")
    (kdir / "kernel.py").write_text(source, encoding="utf-8")
    (kdir / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(username)), encoding="utf-8")

    push_kernel(kdir)

    ref = f"{username}/{SLUG}"
    deadline = time.time() + timeout_min * 60
    last = ""
    time.sleep(20)
    while time.time() < deadline:
        st = _kaggle("kernels", "status", ref, timeout=60)
        status = parse_status(st.stdout + st.stderr)
        if status != last:
            print(f"Kaggle kernel status: {status} ({(st.stdout or st.stderr).strip()[:120]})")
            last = status
        if status in {"complete", "error", "cancelled"}:
            break
        time.sleep(30)
    else:
        raise RuntimeError(f"Kaggle kernel did not finish within {timeout_min} minutes.")

    out_dir = work_dir / "kaggle_out"
    out_dir.mkdir(exist_ok=True)
    out = _kaggle("kernels", "output", ref, "-p", str(out_dir), timeout=900)
    print((out.stdout or out.stderr).strip()[:300])
    for log in out_dir.glob("*.log"):
        tail = log.read_text(encoding="utf-8", errors="ignore")[-2500:]
        print(f"--- Kaggle log tail ({log.name}) ---\n{tail}")
    for errf in sorted(out_dir.glob("error_*.txt")):
        tail = errf.read_text(encoding="utf-8", errors="ignore")[-1500:]
        print(f"--- Kaggle job error ({errf.name}) ---\n{tail}")
    clips: dict[int, Path] = {}
    for f in out_dir.glob("clip_*.mp4"):
        m = re.match(r"clip_(\d+)\.mp4", f.name)
        if m and f.stat().st_size > 10_000:
            clips[int(m.group(1))] = f
    if last != "complete" and not clips:
        raise RuntimeError(f"Kaggle kernel ended with status '{last}' and produced no clips.")
    return clips


if __name__ == "__main__":
    print("kaggle_video is a library; run scripts/flow_director.py with video_engine=kaggle.", file=sys.stderr)
