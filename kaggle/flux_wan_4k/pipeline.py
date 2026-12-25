"""Flux.1 Dev photo -> Wan 2.2 (5B) image-to-video -> 4K upscale, headless ComfyUI on a Kaggle T4.

Edit the settings block, then Run All. Outputs land in /kaggle/working.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

# ---------------- settings ----------------
PHOTO_PROMPT = ("Photorealistic portrait of a young Indian woman in a red silk saree standing on a "
                "Varanasi ghat at golden hour, soft rim light, 85mm lens, shallow depth of field, "
                "natural skin texture")
MOTION_PROMPT = ("She slowly turns her head toward the camera and smiles, her saree and hair move "
                 "gently in the breeze, river water shimmers, slow cinematic push-in")
NEGATIVE = "blurry, low quality, distorted face, extra fingers, watermark, text, static"
SEED = 42
FRAMES = 81                 # must be 4n+1; 81 frames at 24 fps = 3.4 s
FPS = 24
STEPS = 20
ASPECT = "16:9"             # "16:9", "9:16" or "1:1"
PHOTO_URL = ""              # your own photo as the first frame (skips Flux)
# Photo mode animates a real picture, so it only offers these fixed, gentle motions (no free prompt).
PHOTO_MOTION = "push_in"
PHOTO_MOTIONS = {
    "push_in": "the subject stays still and natural, slow cinematic camera push-in",
    "smile": "the subject gently smiles and blinks, subtle natural head movement, camera holds steady",
    "breeze": "a light breeze moves hair and fabric softly, soft natural light, camera holds steady",
    "pan": "the subject stays still and natural, slow smooth camera pan to the side",
}
# ------------------------------------------

OVERRIDES = ""  # filled in by scripts/run_flux_wan_4k.py
if OVERRIDES:
    import base64
    given = json.loads(base64.b64decode(OVERRIDES))
    PHOTO_PROMPT = given.get("photo_prompt") or PHOTO_PROMPT
    if given.get("photo_prompt"):
        MOTION_PROMPT = PHOTO_PROMPT + ", natural smooth motion, slow cinematic camera push-in"
    ASPECT = given.get("aspect") or ASPECT
    PHOTO_URL = given.get("photo_url") or PHOTO_URL
    PHOTO_MOTION = given.get("motion") or PHOTO_MOTION
if PHOTO_URL:
    MOTION_PROMPT = PHOTO_MOTIONS[PHOTO_MOTION]
    NEGATIVE += ", nudity, undressing, revealing clothing, violence"
(WIDTH, HEIGHT), OUT_SIZE = {
    "16:9": ((1280, 704), (3840, 2160)),
    "9:16": ((704, 1280), (2160, 3840)),
    "1:1": ((960, 960), (2160, 2160)),
}[ASPECT]

COMFY_COMMIT = "9d14e3326bcb3e7ada2afbd12ec6d19cd92c9935"
ROOT = "/tmp/flux_wan"                  # large scratch disk, not saved as output
COMFY = f"{ROOT}/ComfyUI"
OUT = "/kaggle/working"
API = "http://127.0.0.1:8188"

HF = "https://huggingface.co"
WAN = f"{HF}/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files"
MODELS = {
    "checkpoints/flux1-dev-fp8.safetensors": [f"{HF}/Comfy-Org/flux1-dev/resolve/main/flux1-dev-fp8.safetensors"],
    "diffusion_models/wan2.2_ti2v_5B_fp16.safetensors": [f"{WAN}/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors"],
    "vae/wan2.2_vae.safetensors": [f"{WAN}/vae/wan2.2_vae.safetensors"],
    "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors": [f"{WAN}/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"],
}
UPSCALERS = {
    "4x-UltraSharp.pth": f"{HF}/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth",
    "RealESRGAN_x4plus.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
}


def sh(*cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def fetch(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sh("wget", "-q", "--tries=3", "-O", path + ".part", url)
    os.replace(path + ".part", path)


def setup():
    os.makedirs(ROOT, exist_ok=True)
    if not os.path.isdir(COMFY):
        sh("git", "clone", "-q", "https://github.com/comfyanonymous/ComfyUI", COMFY)
        sh("git", "-C", COMFY, "checkout", "-q", COMFY_COMMIT)
    sh(sys.executable, "-m", "pip", "install", "-q", "-r", f"{COMFY}/requirements.txt")
    for rel, urls in MODELS.items():
        if PHOTO_URL and rel.startswith("checkpoints/"):
            continue                      # Flux is not needed for your own photo
        if not os.path.exists(f"{COMFY}/models/{rel}"):
            fetch(urls[0], f"{COMFY}/models/{rel}")


def api(path, data=None):
    req = urllib.request.Request(API + path, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            body = r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{path}: {e.read().decode()[:2000]}") from e
    return json.loads(body) if body else {}


def start_server():
    log = open(f"{ROOT}/comfy.log", "w")
    proc = subprocess.Popen([sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188"],
                            cwd=COMFY, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(180):
        if proc.poll() is not None:
            break
        try:
            api("/system_stats")
            return proc
        except OSError:
            time.sleep(2)
    raise RuntimeError("ComfyUI did not start:\n" + open(f"{ROOT}/comfy.log").read()[-3000:])


def run_graph(graph):
    pid = api("/prompt", {"prompt": graph})["prompt_id"]
    start = time.time()
    while True:
        hist = api(f"/history/{pid}")
        if pid in hist:
            break
        if time.time() - start > 3 * 3600:
            raise TimeoutError("ComfyUI job took more than 3 hours")
        time.sleep(10)
    entry = hist[pid]
    if entry.get("status", {}).get("status_str") != "success":
        raise RuntimeError(json.dumps(entry.get("status"))[-3000:])
    print(f"done in {time.time() - start:.0f}s", flush=True)
    return [f"{COMFY}/output/{i['subfolder']}/{i['filename']}"
            for o in entry["outputs"].values() for i in o.get("images", [])]


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def flux_graph():
    return {
        "1": node("CheckpointLoaderSimple", ckpt_name="flux1-dev-fp8.safetensors"),
        "2": node("CLIPTextEncode", clip=["1", 1], text=PHOTO_PROMPT),
        "3": node("FluxGuidance", conditioning=["2", 0], guidance=3.5),
        "4": node("CLIPTextEncode", clip=["1", 1], text=""),
        "5": node("EmptySD3LatentImage", width=WIDTH, height=HEIGHT, batch_size=1),
        "6": node("KSampler", model=["1", 0], positive=["3", 0], negative=["4", 0], latent_image=["5", 0],
                  seed=SEED, steps=20, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0),
        "7": node("VAEDecode", samples=["6", 0], vae=["1", 2]),
        "8": node("SaveImage", images=["7", 0], filename_prefix="photo"),
    }


def wan_graph():
    return {
        "1": node("UNETLoader", unet_name="wan2.2_ti2v_5B_fp16.safetensors", weight_dtype="default"),
        "2": node("CLIPLoader", clip_name="umt5_xxl_fp8_e4m3fn_scaled.safetensors", type="wan"),
        "3": node("VAELoader", vae_name="wan2.2_vae.safetensors"),
        "4": node("CLIPTextEncode", clip=["2", 0], text=MOTION_PROMPT),
        "5": node("CLIPTextEncode", clip=["2", 0], text=NEGATIVE),
        "6": node("LoadImage", image="photo.png"),
        "7": node("Wan22ImageToVideoLatent", vae=["3", 0], start_image=["6", 0], width=WIDTH, height=HEIGHT,
                  length=FRAMES, batch_size=1),
        "8": node("ModelSamplingSD3", model=["1", 0], shift=8.0),
        "9": node("KSampler", model=["8", 0], positive=["4", 0], negative=["5", 0], latent_image=["7", 0],
                  seed=SEED, steps=STEPS, cfg=5.0, sampler_name="uni_pc", scheduler="simple", denoise=1.0),
        "10": node("VAEDecodeTiled", samples=["9", 0], vae=["3", 0], tile_size=512, overlap=64,
                   temporal_size=32, temporal_overlap=8),
        "11": node("SaveImage", images=["10", 0], filename_prefix="frame"),
    }


def use_photo(target):
    """Download the reference photo, turn it upright and crop it to the video shape."""
    from PIL import Image, ImageOps

    fetch(PHOTO_URL, f"{ROOT}/reference")
    img = ImageOps.exif_transpose(Image.open(f"{ROOT}/reference")).convert("RGB")
    ImageOps.fit(img, (WIDTH, HEIGHT), Image.LANCZOS, centering=(0.5, 0.35)).save(target)


def encode(frame_paths, target):
    lst = f"{ROOT}/frames.txt"
    with open(lst, "w") as f:
        f.writelines(f"file '{p}'\nduration {1 / FPS}\n" for p in frame_paths)
    sh("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
       "-r", str(FPS), "-frames:v", str(len(frame_paths)),
       "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", target)


def upscale_4k(frame_paths, weights, out_dir, tile=512, pad=16):
    """Tiled, half precision, one worker per GPU. Frames go to disk, so memory stays flat."""
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from spandrel import ModelLoader

    gpus = torch.cuda.device_count()
    devices = [f"cuda:{i}" for i in range(gpus)] or ["cpu"]
    os.makedirs(out_dir, exist_ok=True)
    done = [f"{out_dir}/{n:05d}.png" for n in range(len(frame_paths))]

    def worker(slot):
        device = devices[slot]
        desc = ModelLoader().load_from_file(weights).eval().to(device)
        half = device != "cpu" and desc.supports_half
        if half:
            desc.half()
        s = desc.scale
        print(f"upscaler on {device} ({torch.cuda.get_device_name(slot) if gpus else 'CPU'}), fp16={half}", flush=True)
        for n in range(slot, len(frame_paths), len(devices)):
            start = time.time()
            img = np.array(Image.open(frame_paths[n]).convert("RGB"))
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
            gpu_s = time.time() - start
            # fill the 4K frame and centre-crop the small aspect-ratio difference
            ImageOps.fit(frame, OUT_SIZE, Image.BICUBIC).save(done[n], compress_level=1)
            if n % 10 < len(devices):
                print(f"frame {n + 1}/{len(frame_paths)}: model {gpu_s:.1f}s, total {time.time() - start:.1f}s", flush=True)

    start = time.time()
    with ThreadPoolExecutor(len(devices)) as pool:
        list(pool.map(worker, range(len(devices))))
    print(f"upscale finished in {(time.time() - start) / 60:.1f} min", flush=True)
    return done


def get_upscaler():
    for name, url in UPSCALERS.items():
        path = f"{ROOT}/upscale/{name}"
        try:
            if not os.path.exists(path):
                fetch(url, path)
            return path
        except subprocess.CalledProcessError:
            print(f"could not download {name}, trying the next one")
    raise RuntimeError("no upscale model could be downloaded")


def main():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU. Kaggle: Settings -> Accelerator -> GPU T4 x2, and turn Internet on.")
    setup()
    upscaler = get_upscaler()
    server = start_server()
    try:
        if PHOTO_URL:
            use_photo(f"{COMFY}/input/photo.png")
        else:
            shutil.copy(run_graph(flux_graph())[0], f"{COMFY}/input/photo.png")
            api("/free", {"unload_models": True, "free_memory": True})
        shutil.copy(f"{COMFY}/input/photo.png", f"{OUT}/photo.png")
        frames = run_graph(wan_graph())
        encode(frames, f"{OUT}/video_720p.mp4")
    except Exception:
        print(open(f"{ROOT}/comfy.log").read()[-4000:])
        raise
    finally:
        server.terminate()
        server.wait(timeout=60)
    encode(upscale_4k(frames, upscaler, f"{ROOT}/frames4k"), f"{OUT}/video_4k.mp4")
    print("upscaler used:", os.path.basename(upscaler))
    print("finished:", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
