# Runs INSIDE a Kaggle GPU notebook (T4). Jobs are injected by scripts/kaggle_video.py.
# EXPERIMENTAL: written without access to Kaggle, so read the log tail printed by the workflow.
import base64
import io
import json
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess
import sys
import traceback

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers", "transformers", "accelerate",
     "sentencepiece", "imageio", "imageio-ffmpeg", "ftfy"],
    check=False,
)

import torch  # noqa: E402
import diffusers  # noqa: E402
from PIL import Image  # noqa: E402
from diffusers.utils import export_to_video  # noqa: E402

if torch.cuda.is_available():
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)

PAYLOAD = json.loads(base64.b64decode("__JOBS_B64__"))
MODEL = PAYLOAD.get("model", "ltx")
W, H = int(PAYLOAD["width"]), int(PAYLOAD["height"])
OUT = "/kaggle/working"
# 16fps with 81 frames = 5.06s of real AI motion using ~3x less attention VRAM than 121f@24fps.
# flow_director motion-interpolates 16fps -> smooth 24fps 1080x1920.
FPS = 16 if MODEL == "ltx" else 24
NEGATIVE = "worst quality, blurry, jittery, distorted, deformed face, melting face, morphing, duplicate person, heavy smoke, fog, haze, motion blur, extra limbs, watermark, text"


def frames_for(seconds):
    # LTX and Wan both want 8k+1 / 4k+1 frame counts.
    if MODEL == "ltx":
        # 65 frames @ 16fps = 4.06s keeps faces crisp and prevents late-clip drift/morphing on T4.
        raw = int(round(seconds * FPS / 8)) * 8 + 1
        return max(41, min(65, raw))
    raw = int(round(seconds * FPS / 8)) * 8 + 1
    return max(49, min(121, raw))


def _pick_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(0)
    # T4 (Turing 7.5) lacks native bf16 memory-efficient SDPA, causing O(N^2) math-SDPA OOM.
    # float16 enables native CUTLASS mem-efficient SDPA and Tensor Cores on T4.
    return torch.bfloat16 if major >= 8 else torch.float16


def _enable_low_vram(pipe):
    for fn_name in ("enable_model_cpu_offload",):
        fn = getattr(pipe, fn_name, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
    try:
        pipe.enable_attention_slicing("max")
    except Exception:
        pass
    vae = getattr(pipe, "vae", None)
    if vae is not None:
        for fn_name in ("enable_tiling", "enable_slicing"):
            fn = getattr(vae, fn_name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass


def load_pipes():
    dtype = _pick_dtype()
    print(f"Using dtype={dtype}, torch={torch.__version__}, diffusers={diffusers.__version__}, res={W}x{H}, fps={FPS}")
    if MODEL == "wan5b":
        from diffusers import WanPipeline

        pipe = WanPipeline.from_pretrained("Wan-AI/Wan2.2-TI2V-5B-Diffusers", torch_dtype=dtype)
        _enable_low_vram(pipe)
        return pipe, pipe
    from diffusers import LTXImageToVideoPipeline, LTXPipeline

    need_t2v = any(not (j.get("image_b64") or j.get("continue_from_prev")) for j in PAYLOAD["jobs"])
    need_i2v = any(bool(j.get("image_b64") or j.get("continue_from_prev")) for j in PAYLOAD["jobs"])
    if need_i2v and not need_t2v:
        i2v = LTXImageToVideoPipeline.from_pretrained("Lightricks/LTX-Video", torch_dtype=dtype)
        _enable_low_vram(i2v)
        return None, i2v
    t2v = LTXPipeline.from_pretrained("Lightricks/LTX-Video", torch_dtype=dtype)
    _enable_low_vram(t2v)
    i2v = LTXImageToVideoPipeline.from_pipe(t2v) if need_i2v else None
    if i2v is not None:
        _enable_low_vram(i2v)
    return t2v, i2v


def run_one(t2v, i2v, job, image):
    n = frames_for(float(job.get("duration", 5)))
    print(f"  generating {n} frames @ {W}x{H} ({n / FPS:.2f}s @ {FPS}fps)...")
    kwargs = dict(
        prompt=job["prompt"], negative_prompt=NEGATIVE, width=W, height=H,
        num_frames=n, num_inference_steps=32,
        generator=torch.Generator("cpu").manual_seed(int(job.get("seed", 0))),
    )
    if MODEL == "wan5b":
        if image is not None:
            kwargs["image"] = image
        frames = t2v(**kwargs, guidance_scale=5.0).frames[0]
    elif image is not None:
        kwargs["guidance_scale"] = 3.5
        frames = i2v(image=image, **kwargs).frames[0]
    else:
        kwargs["guidance_scale"] = 3.5
        frames = t2v(**kwargs).frames[0]
    return frames


def main():
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        print("GPU:", torch.cuda.get_device_name(0), f"cc={cap}", "model:", MODEL)
    else:
        print("GPU: none model:", MODEL)
    t2v, i2v = load_pipes()
    last_frame = None
    for job in PAYLOAD["jobs"]:
        idx = int(job["index"])
        try:
            image = None
            if job.get("continue_from_prev") and last_frame is not None:
                image = last_frame
            elif job.get("image_b64"):
                image = Image.open(io.BytesIO(base64.b64decode(job["image_b64"]))).convert("RGB").resize((W, H))
            print(f"[job {idx}] {job.get('duration')}s, {'image' if image is not None else 'text'}-to-video")
            with torch.inference_mode():
                frames = run_one(t2v, i2v, job, image)
            export_to_video(frames, f"{OUT}/clip_{idx}.mp4", fps=FPS)
            print(f"[job {idx}] saved {OUT}/clip_{idx}.mp4 ({len(frames)} frames)")
            last_frame = frames[-1] if not hasattr(frames[-1], "convert") else frames[-1].convert("RGB")
            torch.cuda.empty_cache()
        except Exception:
            traceback.print_exc()
            last_frame = None
            torch.cuda.empty_cache()
            with open(f"{OUT}/error_{idx}.txt", "w") as fh:
                fh.write(traceback.format_exc())


main()
