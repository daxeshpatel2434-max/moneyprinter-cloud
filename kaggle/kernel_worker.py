# Runs INSIDE a Kaggle GPU notebook (T4). Jobs are injected by scripts/kaggle_video.py.
# EXPERIMENTAL: written without access to Kaggle, so read the log tail printed by the workflow.
import base64
import io
import json
import os
import subprocess
import sys
import traceback

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers", "transformers", "accelerate",
     "sentencepiece", "imageio", "imageio-ffmpeg", "ftfy"],
    check=False,
)

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from diffusers.utils import export_to_video  # noqa: E402

PAYLOAD = json.loads(base64.b64decode("__JOBS_B64__"))
MODEL = PAYLOAD.get("model", "ltx")
W, H = int(PAYLOAD["width"]), int(PAYLOAD["height"])
OUT = "/kaggle/working"
FPS = 24
NEGATIVE = "worst quality, blurry, jittery, distorted, deformed face, extra limbs, watermark, text"


def frames_for(seconds):
    # LTX and Wan both want 8k+1 / 4k+1 frame counts.
    return int(round(seconds * FPS / 8)) * 8 + 1


def load_pipes():
    if MODEL == "wan5b":
        from diffusers import WanPipeline

        pipe = WanPipeline.from_pretrained("Wan-AI/Wan2.2-TI2V-5B-Diffusers", torch_dtype=torch.bfloat16)
        pipe.enable_model_cpu_offload()
        return pipe, pipe
    from diffusers import LTXImageToVideoPipeline, LTXPipeline

    t2v = LTXPipeline.from_pretrained("Lightricks/LTX-Video", torch_dtype=torch.bfloat16)
    t2v.enable_model_cpu_offload()
    i2v = LTXImageToVideoPipeline.from_pipe(t2v)
    i2v.enable_model_cpu_offload()
    return t2v, i2v


def run_one(t2v, i2v, job, image):
    n = frames_for(float(job.get("duration", 5)))
    kwargs = dict(
        prompt=job["prompt"], negative_prompt=NEGATIVE, width=W, height=H,
        num_frames=n, num_inference_steps=30,
        generator=torch.Generator("cpu").manual_seed(int(job.get("seed", 0))),
    )
    if MODEL == "wan5b":
        if image is not None:
            kwargs["image"] = image
        frames = t2v(**kwargs, guidance_scale=5.0).frames[0]
    elif image is not None:
        frames = i2v(image=image, **kwargs).frames[0]
    else:
        frames = t2v(**kwargs).frames[0]
    return frames


def main():
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", "model:", MODEL)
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
            frames = run_one(t2v, i2v, job, image)
            export_to_video(frames, f"{OUT}/clip_{idx}.mp4", fps=FPS)
            last_frame = frames[-1] if not hasattr(frames[-1], "convert") else frames[-1].convert("RGB")
            torch.cuda.empty_cache()
        except Exception:
            traceback.print_exc()
            last_frame = None
            with open(f"{OUT}/error_{idx}.txt", "w") as fh:
                fh.write(traceback.format_exc())


main()
