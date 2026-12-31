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
    """Return 'running' | 'complete' | 'error' | 'cancelled' | 'queued' | 'unknown' from `kaggle kernels status` output."""
    low = (text or "").lower()
    if "complete" in low:
        return "complete"
    if "error" in low or "failed" in low:
        return "error"
    if "cancel" in low:
        return "cancelled"
    if "running" in low:
        return "running"
    if "queued" in low:
        return "queued"
    return "unknown"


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


def wait_for_kernel(
    ref: str,
    *,
    max_wait_min: int = 90,
    queue_timeout_min: int = 30,
    poll_sec: int = 30,
    max_status_errors: int = 5,
    initial_sleep: int = 20,
) -> tuple[str, bool, str]:
    """Poll `kaggle kernels status` with separate queue and running timeouts.

    `queue_timeout_min` caps how long the kernel may stay queued before failing fast.
    `max_wait_min` caps execution time once the kernel enters `running`.
    Returns (last_status, saw_running, timed_out_reason).
    """
    start = time.time()
    queue_deadline = start + queue_timeout_min * 60
    run_deadline: float | None = None
    hard_deadline = start + (queue_timeout_min + max_wait_min + 15) * 60
    last = ""
    last_log = 0.0
    status_errors = 0
    saw_running = False
    timed_out_reason = ""

    if initial_sleep > 0:
        time.sleep(initial_sleep)

    while time.time() < hard_deadline:
        now = time.time()
        elapsed_min = (now - start) / 60
        try:
            st = _kaggle("kernels", "status", ref, timeout=60)
            raw = (st.stdout + "\n" + st.stderr).strip()
        except subprocess.TimeoutExpired:
            status_errors += 1
            print(f"[{elapsed_min:.1f}m] Kaggle status check timed out ({status_errors}/{max_status_errors})", flush=True)
            if status_errors >= max_status_errors:
                timed_out_reason = "Repeated timeouts calling `kaggle kernels status`."
                break
            time.sleep(poll_sec)
            continue

        status = parse_status(raw)
        if st.returncode != 0 or status == "unknown":
            status_errors += 1
            print(
                f"[{elapsed_min:.1f}m] Kaggle status unexpected "
                f"(rc={st.returncode}, {status_errors}/{max_status_errors}): {raw[:300]}",
                flush=True,
            )
            if status_errors >= max_status_errors:
                timed_out_reason = f"Repeated invalid Kaggle status responses: {raw[:300]}"
                break
        else:
            status_errors = 0

        if status == "running" and not saw_running:
            saw_running = True
            run_deadline = now + max_wait_min * 60
            print(f"[{elapsed_min:.1f}m] Kaggle kernel started running (render timeout: {max_wait_min} min).", flush=True)
        if status != last or now - last_log >= 300:
            print(f"[{elapsed_min:.1f}m] Kaggle: {status} | {raw[:200]}", flush=True)
            last = status
            last_log = now
        if status in {"complete", "error", "cancelled"}:
            break
        if not saw_running and status == "queued" and now >= queue_deadline:
            timed_out_reason = (
                f"Kaggle kernel stayed queued for {queue_timeout_min} minutes without starting. "
                "Check Kaggle Active Events / weekly GPU quota, or use the free Google Colab notebook."
            )
            break
        if saw_running and run_deadline is not None and now >= run_deadline:
            timed_out_reason = (
                f"Kaggle kernel did not finish within {max_wait_min} minutes after starting (last status: {last or 'none'})."
            )
            break
        time.sleep(poll_sec)
    else:
        timed_out_reason = f"Kaggle kernel exceeded total wait limit (last status: {last or 'none'})."

    return last, saw_running, timed_out_reason


def run_kaggle_jobs(
    jobs: list[dict[str, Any]],
    work_dir: Path,
    *,
    model: str = "ltx",
    aspect: str = "9:16",
    timeout_min: int = 35,
    queue_timeout_min: int = 15,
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
    (kdir / "kernel.py").write_text(render_kernel_source(build_job_payload(jobs, model=model, aspect=aspect)), encoding="utf-8")
    (kdir / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(username)), encoding="utf-8")

    push_kernel(kdir)

    ref = f"{username}/{SLUG}"
    last, saw_running, timed_out_reason = wait_for_kernel(
        ref, max_wait_min=timeout_min, queue_timeout_min=queue_timeout_min
    )
    if timed_out_reason:
        raise RuntimeError(timed_out_reason)

    out_dir = work_dir / "kaggle_out"
    out_dir.mkdir(exist_ok=True)
    if last in {"complete", "error", "cancelled"} or saw_running:
        out = _kaggle("kernels", "output", ref, "-p", str(out_dir), timeout=600)
        print((out.stdout or out.stderr).strip()[:300])
    for log in out_dir.glob("*.log"):
        tail = log.read_text(encoding="utf-8", errors="ignore")[-1500:]
        print(f"--- Kaggle log tail ({log.name}) ---\n{tail}")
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
