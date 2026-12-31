#!/usr/bin/env python3
"""Build colab/free_wan22_colab.ipynb cleanly so JSON escaping stays exact."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "free_wan22_colab.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str, *, form: bool = False) -> dict:
    meta = {"cellView": "form"} if form else {}
    return {"cell_type": "code", "execution_count": None, "metadata": meta, "outputs": [], "source": text.splitlines(keepends=True)}


CELL_INTRO = """# MoneyPrinter Cloud — Free Google Colab AI Video Studio (No Kaggle Queue)

**100% Free** video generation on Colab's free T4 GPU with **Google Drive model caching** (models download once, not every run!).

### Quick start (3 steps)
1. **Runtime → Change runtime type → T4 GPU → Save**
2. Edit settings in **Step 1 (Settings)** below
3. Click **Runtime → Run all** (when prompted, allow Google Drive access so models stay cached)

> **Tip for Colab Free (1× T4 GPU):** Keep `MODEL_PROFILE = "wan22_5b_fast"` and `DURATION_SEC = "5"` for the fastest, safest run without RAM/VRAM crashes.
"""

CELL_SETTINGS = """#@title Step 1 — Settings (edit and run)
MODE = "photo_to_video"  #@param ["photo_to_video", "text_to_video"]
MODEL_PROFILE = "wan22_5b_fast"  #@param ["wan22_5b_fast", "wan22_14b_quality"]
DURATION_SEC = "5"  #@param ["5", "10"]
ASPECT = "9:16"  #@param ["9:16", "16:9", "1:1"]
QUALITY_14B = "fast"  #@param ["fast", "best"]
PROMPT = "A young woman smiling at sunset by the ocean, cinematic natural motion, photorealistic"  #@param {type:"string"}
PROMPT_PART2 = ""  #@param {type:"string"}
MOTION_1 = "push_in"  #@param ["push_in", "walk", "turn_smile", "wave", "breeze", "orbit"]
MOTION_2 = "turn_smile"  #@param ["push_in", "walk", "turn_smile", "wave", "breeze", "orbit"]
PHOTO_URL = ""  #@param {type:"string"}
UPSCALE_1080P = True  #@param {type:"boolean"}
USE_DRIVE_CACHE = True  #@param {type:"boolean"}
AUTO_DOWNLOAD = True  #@param {type:"boolean"}
SEED = 42  #@param {type:"integer"}

print("Settings loaded:", {
    "MODE": MODE,
    "MODEL_PROFILE": MODEL_PROFILE,
    "DURATION_SEC": DURATION_SEC,
    "ASPECT": ASPECT,
    "QUALITY_14B": QUALITY_14B,
    "UPSCALE_1080P": UPSCALE_1080P,
    "USE_DRIVE_CACHE": USE_DRIVE_CACHE,
})
"""

CELL_GPU_DRIVE = """#@title Step 2 — Check GPU & Mount Google Drive Cache
import os
import subprocess
import torch

if not torch.cuda.is_available():
    raise RuntimeError("No GPU found! Go to Runtime -> Change runtime type -> T4 GPU, then run again.")

print("GPU:", torch.cuda.get_device_name(0), f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB VRAM)")

DRIVE_ROOT = None
MODEL_CACHE_DIR = "/content/models_cache"
OUTPUT_DIR = "/content/outputs"

if USE_DRIVE_CACHE:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_ROOT = "/content/drive/MyDrive/moneyprinter_cloud"
    MODEL_CACHE_DIR = f"{DRIVE_ROOT}/models"
    OUTPUT_DIR = f"{DRIVE_ROOT}/outputs"

os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
print("Model cache:", MODEL_CACHE_DIR)
print("Outputs dir:", OUTPUT_DIR)
"""

CELL_SETUP = """#@title Step 3 — Install ComfyUI & Download/Cache Models
import os
import subprocess
import sys
import time

COMFY_COMMIT = "9d14e3326bcb3e7ada2afbd12ec6d19cd92c9935"
WORK_ROOT = "/content/studio"
COMFY = f"{WORK_ROOT}/ComfyUI"
HF = "https://huggingface.co"
WAN22 = f"{HF}/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files"
WAN21 = f"{HF}/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files"
UPSCALER_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"

def sh(*cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

def ensure_file(url: str, cached_path: str, link_path: str | None = None):
    os.makedirs(os.path.dirname(cached_path), exist_ok=True)
    if os.path.exists(cached_path) and os.path.getsize(cached_path) > 1_000_000:
        print(f"Using cached: {os.path.basename(cached_path)}", flush=True)
    else:
        tmp = cached_path + ".part"
        print(f"Downloading (one-time if Drive cache is on): {os.path.basename(cached_path)}", flush=True)
        t0 = time.time()
        sh("wget", "-q", "--show-progress", "--tries=3", "-O", tmp, url)
        os.replace(tmp, cached_path)
        print(f"Saved in {(time.time() - t0) / 60:.1f} min", flush=True)
    if link_path:
        os.makedirs(os.path.dirname(link_path), exist_ok=True)
        if os.path.lexists(link_path):
            os.remove(link_path)
        os.symlink(cached_path, link_path)

os.makedirs(WORK_ROOT, exist_ok=True)
if not os.path.isdir(COMFY):
    sh("git", "clone", "-q", "https://github.com/comfyanonymous/ComfyUI", COMFY)
    sh("git", "-C", COMFY, "checkout", "-q", COMFY_COMMIT)
sh(sys.executable, "-m", "pip", "install", "-q", "-r", f"{COMFY}/requirements.txt", "spandrel", "pillow")

if MODEL_PROFILE == "wan22_5b_fast":
    NEEDED_MODELS = {
        "diffusion_models/wan2.2_ti2v_5B_fp16.safetensors": f"{WAN22}/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
        "vae/wan2.2_vae.safetensors": f"{WAN22}/vae/wan2.2_vae.safetensors",
        "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors": f"{WAN22}/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    }
else:
    NEEDED_MODELS = {
        **{f"diffusion_models/wan2.2_i2v_{n}_noise_14B_fp8_scaled.safetensors":
           f"{WAN22}/diffusion_models/wan2.2_i2v_{n}_noise_14B_fp8_scaled.safetensors" for n in ("high", "low")},
        **{f"loras/wan2.2_i2v_lightx2v_4steps_lora_v1_{n}_noise.safetensors":
           f"{WAN22}/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_{n}_noise.safetensors" for n in ("high", "low")},
        "vae/wan_2.1_vae.safetensors": f"{WAN22}/vae/wan_2.1_vae.safetensors",
        "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors":
            f"{WAN21}/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "frame_interpolation/rife_v4.26.safetensors":
            f"{HF}/Comfy-Org/frame_interpolation/resolve/main/frame_interpolation/rife_v4.26.safetensors",
    }
    if MODE == "text_to_video":
        NEEDED_MODELS["checkpoints/flux1-dev-fp8.safetensors"] = f"{HF}/Comfy-Org/flux1-dev/resolve/main/flux1-dev-fp8.safetensors"

for rel, url in NEEDED_MODELS.items():
    ensure_file(url, f"{MODEL_CACHE_DIR}/{rel}", f"{COMFY}/models/{rel}")

UPSCALER_PATH = f"{MODEL_CACHE_DIR}/upscale/RealESRGAN_x2plus.pth"
if UPSCALE_1080P:
    ensure_file(UPSCALER_URL, UPSCALER_PATH)

print("Setup complete!")
"""

CELL_PHOTO = """#@title Step 4 — Prepare Input Photo (photo_to_video only)
import os
import subprocess

INPUT_PHOTO = None
if MODE == "photo_to_video":
    if PHOTO_URL.strip():
        INPUT_PHOTO = f"{WORK_ROOT}/input_ref"
        subprocess.run(["wget", "-q", "--tries=3", "-O", INPUT_PHOTO, PHOTO_URL.strip()], check=True)
        print("Downloaded photo from URL:", PHOTO_URL.strip())
    else:
        from google.colab import files
        print("Upload a JPG/PNG/WEBP photo:")
        uploaded = files.upload()
        if not uploaded:
            raise RuntimeError("No photo uploaded. Upload a photo or switch MODE to text_to_video.")
        first_name = next(iter(uploaded.keys()))
        INPUT_PHOTO = f"{WORK_ROOT}/{first_name}"
        with open(INPUT_PHOTO, "wb") as f:
            f.write(uploaded[first_name])
        print("Using uploaded photo:", first_name)
else:
    print("Text-to-video mode: no input photo needed.")
"""

CELL_RUN = """#@title Step 5 — Generate Video (saves Part 1 early!)
import glob
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from PIL import Image, ImageOps

PHOTO_MOTIONS = {
    "push_in": "the subject breathes and blinks naturally while the camera slowly pushes in",
    "walk": "the person walks forward toward the camera with natural steps, the camera moves back smoothly",
    "turn_smile": "the person turns their head toward the camera and smiles warmly, natural expressive movement",
    "wave": "the person raises one hand, waves at the camera and smiles",
    "breeze": "a strong breeze moves hair and clothes, leaves drift, the person blinks and shifts naturally",
    "orbit": "the camera circles smoothly around the subject, the subject moves naturally",
}
NEGATIVE = ("blurry, low quality, static, frozen frame, distorted face, deformed hands, extra fingers, "
            "watermark, text, subtitles, overexposed, nudity, undressing, revealing clothing")

if MODEL_PROFILE == "wan22_5b_fast":
    SIZES = {"16:9": ((896, 512), (1920, 1080)), "9:16": ((512, 896), (1080, 1920)), "1:1": ((640, 640), (1080, 1080))}
    GEN_FPS = 24
    PART_FRAMES = 81  # ~3.4s per part at 24fps (safe & fast on Colab Free T4)
else:
    SIZES = {"16:9": ((832, 480), (1920, 1080)), "9:16": ((480, 832), (1080, 1920)), "1:1": ((640, 640), (1080, 1080))}
    GEN_FPS = 16
    PART_FRAMES = 81  # ~5.0s per part at 16fps (RIFE doubles to 32fps)

(WIDTH, HEIGHT), OUT_SIZE = SIZES[ASPECT]
PARTS = 1 if str(DURATION_SEC) == "5" else 2
API = "http://127.0.0.1:8188"
START = time.time()
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

def log(msg):
    print(f"[{(time.time() - START) / 60:5.1f} min] {msg}", flush=True)

def api(path, data=None):
    req = urllib.request.Request(
        API + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            body = r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{path}: {e.read().decode()[:3000]}") from e
    return json.loads(body) if body else {}

def start_server():
    out = open(f"{WORK_ROOT}/comfy.log", "w")
    proc = subprocess.Popen(
        [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188", "--lowvram"],
        cwd=COMFY, stdout=out, stderr=subprocess.STDOUT,
    )
    for _ in range(180):
        if proc.poll() is not None:
            break
        try:
            api("/system_stats")
            return proc
        except OSError:
            time.sleep(2)
    raise RuntimeError("ComfyUI did not start:\\n" + open(f"{WORK_ROOT}/comfy.log").read()[-3000:])

def run_graph(graph, label):
    t0 = time.time()
    pid = api("/prompt", {"prompt": graph})["prompt_id"]
    while True:
        hist = api(f"/history/{pid}")
        if pid in hist:
            break
        if time.time() - t0 > 2 * 3600:
            raise TimeoutError(f"{label} exceeded 2 hours")
        time.sleep(5)
    entry = hist[pid]
    if entry.get("status", {}).get("status_str") != "success":
        raise RuntimeError(json.dumps(entry.get("status"))[-3000:])
    log(f"{label} done in {time.time() - t0:.0f}s")
    return [f"{COMFY}/output/{i['subfolder']}/{i['filename']}"
            for o in entry["outputs"].values() for i in o.get("images", [])]

def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}

def encode_list(frame_paths, fps, target):
    lst = f"{WORK_ROOT}/frames.txt"
    with open(lst, "w") as f:
        f.writelines(f"file '{p}'\\nduration {1 / fps}\\n" for p in frame_paths)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
        "-r", str(fps), "-frames:v", str(len(frame_paths)),
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", target,
    ], check=True)

def flux_graph():
    return {
        "1": node("CheckpointLoaderSimple", ckpt_name="flux1-dev-fp8.safetensors"),
        "2": node("CLIPTextEncode", clip=["1", 1], text=PROMPT),
        "3": node("FluxGuidance", conditioning=["2", 0], guidance=3.5),
        "4": node("CLIPTextEncode", clip=["1", 1], text=""),
        "5": node("EmptySD3LatentImage", width=WIDTH * 3 // 2 // 16 * 16, height=HEIGHT * 3 // 2 // 16 * 16, batch_size=1),
        "6": node("KSampler", model=["1", 0], positive=["3", 0], negative=["4", 0], latent_image=["5", 0],
                  seed=int(SEED), steps=20, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0),
        "7": node("VAEDecode", samples=["6", 0], vae=["1", 2]),
        "8": node("SaveImage", images=["7", 0], filename_prefix="photo"),
    }

def wan5b_graph(start_image, prompt, seed, prefix):
    lat_inputs = dict(vae=["3", 0], width=WIDTH, height=HEIGHT, length=PART_FRAMES, batch_size=1)
    g = {
        "1": node("UNETLoader", unet_name="wan2.2_ti2v_5B_fp16.safetensors", weight_dtype="default"),
        "2": node("CLIPLoader", clip_name="umt5_xxl_fp8_e4m3fn_scaled.safetensors", type="wan"),
        "3": node("VAELoader", vae_name="wan2.2_vae.safetensors"),
        "4": node("CLIPTextEncode", clip=["2", 0], text=prompt),
        "5": node("CLIPTextEncode", clip=["2", 0], text=NEGATIVE),
    }
    if start_image:
        g["6"] = node("LoadImage", image=start_image)
        lat_inputs["start_image"] = ["6", 0]
    g["7"] = node("Wan22ImageToVideoLatent", **lat_inputs)
    g["8"] = node("ModelSamplingSD3", model=["1", 0], shift=8.0)
    g["9"] = node("KSampler", model=["8", 0], positive=["4", 0], negative=["5", 0], latent_image=["7", 0],
                  seed=seed, steps=20, cfg=5.0, sampler_name="uni_pc", scheduler="simple", denoise=1.0)
    g["10"] = node("VAEDecodeTiled", samples=["9", 0], vae=["3", 0], tile_size=384, overlap=64,
                   temporal_size=32, temporal_overlap=8)
    g["11"] = node("SaveImage", images=["10", 0], filename_prefix=prefix)
    return g

def wan14b_graph(start_image, prompt, seed, prefix):
    g = {
        "clip": node("CLIPLoader", clip_name="umt5_xxl_fp8_e4m3fn_scaled.safetensors", type="wan"),
        "vae": node("VAELoader", vae_name="wan_2.1_vae.safetensors"),
        "pos": node("CLIPTextEncode", clip=["clip", 0], text=prompt),
        "neg": node("CLIPTextEncode", clip=["clip", 0], text=NEGATIVE),
        "img": node("LoadImage", image=start_image),
        "i2v": node("WanImageToVideo", positive=["pos", 0], negative=["neg", 0], vae=["vae", 0],
                    start_image=["img", 0], width=WIDTH, height=HEIGHT, length=PART_FRAMES, batch_size=1),
    }
    for n in ("high", "low"):
        g[f"unet_{n}"] = node("UNETLoader", unet_name=f"wan2.2_i2v_{n}_noise_14B_fp8_scaled.safetensors", weight_dtype="default")
        g[f"lora_{n}"] = node("LoraLoaderModelOnly", model=[f"unet_{n}", 0], strength_model=1.0,
                              lora_name=f"wan2.2_i2v_lightx2v_4steps_lora_v1_{n}_noise.safetensors")
        g[f"shift_{n}"] = node("ModelSamplingSD3", model=[f"lora_{n}", 0], shift=5.0)
    g["shift_plain"] = node("ModelSamplingSD3", model=["unet_high", 0], shift=5.0)
    latent = ["i2v", 2]
    if QUALITY_14B == "fast":
        steps, stages = 4, (("s2", "shift_high", 1.0, 0, 2), ("s3", "shift_low", 1.0, 2, 4))
    else:
        steps, stages = 6, (("s1", "shift_plain", 3.5, 0, 2), ("s2", "shift_high", 1.0, 2, 3), ("s3", "shift_low", 1.0, 3, 6))
    for name, model, cfg, first, last in stages:
        g[name] = node("KSamplerAdvanced", model=[model, 0], positive=["i2v", 0], negative=["i2v", 1],
                       latent_image=latent, add_noise="enable" if first == 0 else "disable", noise_seed=seed,
                       steps=steps, cfg=cfg, sampler_name="euler", scheduler="simple", start_at_step=first,
                       end_at_step=last, return_with_leftover_noise="enable" if last < steps else "disable")
        latent = [name, 0]
    g["dec"] = node("VAEDecodeTiled", samples=latent, vae=["vae", 0], tile_size=384, overlap=64,
                    temporal_size=32, temporal_overlap=8)
    g["save"] = node("SaveImage", images=["dec", 0], filename_prefix=prefix)
    return g

def interpolate_rife(frames, chunk=16):
    smooth = []
    for first in range(0, len(frames) - 1, chunk):
        part = frames[first:first + chunk + 1]
        g = {"m": node("FrameInterpolationModelLoader", model_name="rife_v4.26.safetensors")}
        batch = None
        for i, path in enumerate(part):
            g[f"l{i}"] = node("LoadImage", image=os.path.relpath(path, f"{COMFY}/input"))
            if batch is None:
                batch = [f"l{i}", 0]
            else:
                g[f"b{i}"] = node("ImageBatch", image1=batch, image2=[f"l{i}", 0])
                batch = [f"b{i}", 0]
        g["r"] = node("FrameInterpolate", interp_model=["m", 0], images=batch, multiplier=2)
        g["s"] = node("SaveImage", images=["r", 0], filename_prefix=f"smooth{first:04d}")
        got = run_graph(g, f"RIFE {first + 1}-{first + len(part)}")
        smooth += got[1:] if first else got
    return smooth

def upscale_frames(frame_paths, out_dir, size, tile=512, pad=16):
    import numpy as np
    import torch
    from spandrel import ModelLoader

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    os.makedirs(out_dir, exist_ok=True)
    done = [f"{out_dir}/{n:05d}.png" for n in range(len(frame_paths))]
    desc = ModelLoader().load_from_file(UPSCALER_PATH).eval().to(device)
    half = device != "cpu" and desc.supports_half
    if half:
        desc.half()
    s = desc.scale
    for n, p in enumerate(frame_paths):
        img = np.array(Image.open(p).convert("RGB"))
        x = torch.from_numpy(img).to(device).permute(2, 0, 1)[None]
        x = (x.half() if half else x.float()) / 255.0
        _, _, h, w = x.shape
        big = torch.zeros(3, h * s, w * s, dtype=torch.uint8, device=device)
        for top in range(0, h, tile):
            for left in range(0, w, tile):
                y0, x0 = max(top - pad, 0), max(left - pad, 0)
                y1, x1 = min(top + tile + pad, h), min(left + tile + pad, w)
                with torch.inference_mode():
                    out = desc(x[:, :, y0:y1, x0:x1])[0].float().clamp(0, 1)
                th, tw = min(tile, h - top) * s, min(tile, w - left) * s
                oy, ox = (top - y0) * s, (left - x0) * s
                big[:, top * s:top * s + th, left * s:left * s + tw] = (
                    out[:, oy:oy + th, ox:ox + tw] * 255).round().to(torch.uint8)
        frame = Image.fromarray(big.permute(1, 2, 0).cpu().numpy())
        ImageOps.fit(frame, size, Image.LANCZOS).save(done[n], compress_level=1)
        if n % 30 == 0:
            log(f"upscaled {n + 1}/{len(frame_paths)}")
    return done

if MODE == "photo_to_video":
    prompts = [PHOTO_MOTIONS[MOTION_1], PHOTO_MOTIONS[MOTION_2]][:PARTS]
else:
    base = PROMPT.strip()
    prompts = [base + ", clear natural motion, cinematic camera movement"]
    if PARTS > 1:
        prompts.append((PROMPT_PART2.strip() or base) + ", the action continues smoothly, cinematic camera movement")

os.makedirs(f"{COMFY}/input/all", exist_ok=True)
start_name = None
server = start_server()
try:
    if MODE == "photo_to_video":
        img = ImageOps.exif_transpose(Image.open(INPUT_PHOTO)).convert("RGB")
        ImageOps.fit(img, (WIDTH, HEIGHT), Image.LANCZOS, centering=(0.5, 0.35)).save(f"{COMFY}/input/start.png")
        start_name = "start.png"
    elif MODEL_PROFILE == "wan22_14b_quality":
        photo_out = run_graph(flux_graph(), "Flux photo")[0]
        api("/free", {"unload_models": True, "free_memory": True})
        img = ImageOps.exif_transpose(Image.open(photo_out)).convert("RGB")
        ImageOps.fit(img, (WIDTH, HEIGHT), Image.LANCZOS, centering=(0.5, 0.35)).save(f"{COMFY}/input/start.png")
        start_name = "start.png"

    frames = []
    for part, p_text in enumerate(prompts):
        g = wan5b_graph(start_name, p_text, int(SEED) + part, f"part{part}") if MODEL_PROFILE == "wan22_5b_fast" else wan14b_graph(start_name, p_text, int(SEED) + part, f"part{part}")
        got = run_graph(g, f"video part {part + 1}/{PARTS}")
        if part:
            got = got[1:]
        for fp in got:
            target = f"{COMFY}/input/all/{len(frames):05d}.png"
            os.replace(fp, target)
            frames.append(target)
        start_name = os.path.relpath(frames[-1], f"{COMFY}/input")
        if part == 0 and PARTS > 1:
            part1_path = f"{OUTPUT_DIR}/video_{STAMP}_part1.mp4"
            encode_list(frames, GEN_FPS, part1_path)
            log(f"Saved early Part 1 backup -> {part1_path}")

    api("/free", {"unload_models": True, "free_memory": True})
    final_fps = GEN_FPS
    if MODEL_PROFILE == "wan22_14b_quality":
        frames = interpolate_rife(frames)
        final_fps = GEN_FPS * 2
except Exception:
    print(open(f"{WORK_ROOT}/comfy.log").read()[-4000:])
    raise
finally:
    server.terminate()
    server.wait(timeout=60)

if UPSCALE_1080P:
    hd_dir = f"{WORK_ROOT}/hd_{STAMP}"
    frames = upscale_frames(frames, hd_dir, OUT_SIZE)

FINAL_VIDEO = f"{OUTPUT_DIR}/video_{STAMP}.mp4"
encode_list(frames, final_fps, FINAL_VIDEO)
log(f"DONE! Saved video -> {FINAL_VIDEO} ({os.path.getsize(FINAL_VIDEO) / 1e6:.1f} MB)")

if AUTO_DOWNLOAD:
    from google.colab import files
    files.download(FINAL_VIDEO)
"""

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "colab": {"name": "MoneyPrinter Free AI Video Studio (Wan 2.2)", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
    },
    "cells": [
        md(CELL_INTRO),
        code(CELL_SETTINGS, form=True),
        code(CELL_GPU_DRIVE, form=True),
        code(CELL_SETUP, form=True),
        code(CELL_PHOTO, form=True),
        code(CELL_RUN, form=True),
    ],
}

OUT.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")
