"""AI Studio on a Kaggle T4 x2.

MODE "generate": 10 s video at 1080p (Flux photo or your photo -> two Wan 2.2 14B parts -> RIFE -> 1080p).
MODE "upscale":  take a finished video and upscale every frame to 4K.
"""
import base64
import glob
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

CONFIG = ""  # base64 JSON, filled in by scripts/run_studio.py

DEFAULTS = {
    "mode": "generate",
    "prompt": "A young Indian man rides a motorcycle along a mountain road at golden hour, cinematic, photorealistic",
    "prompt2": "",          # what happens in the second 5 seconds (text mode)
    "photo_url": "",        # your own photo as the first frame
    "motion": "push_in",    # photo mode: motion for seconds 0-5
    "motion2": "push_in",   # photo mode: motion for seconds 5-10
    "aspect": "16:9",
    "video_url": "",        # upscale mode
    "seed": 42,
    "quality": "best",      # "best" (6 steps) or "fast" (4 steps, about half the render time)
    "duration": "10",       # "5" (1 part) or "10" (2 chained parts)
}
CFG = dict(DEFAULTS)
if CONFIG:
    CFG.update({k: v for k, v in json.loads(base64.b64decode(CONFIG)).items() if v not in ("", None)})

# Photo mode animates a real picture, so it offers only these fixed motions (no free prompt).
PHOTO_MOTIONS = {
    "push_in": "the subject breathes and blinks naturally while the camera slowly pushes in",
    "walk": "the person walks forward toward the camera with natural steps, the camera moves back smoothly",
    "turn_smile": "the person turns their head toward the camera and smiles warmly, natural expressive movement",
    "wave": "the person raises one hand, waves at the camera and smiles",
    "breeze": "a strong breeze moves hair and clothes, leaves drift, the person blinks and shifts naturally",
    "orbit": "the camera circles smoothly around the subject, the subject moves naturally",
}
SIZES = {"16:9": ((832, 480), (1920, 1080)), "9:16": ((480, 832), (1080, 1920)), "1:1": ((640, 640), (1080, 1080))}
NEGATIVE = ("blurry, low quality, static, frozen frame, distorted face, deformed hands, extra fingers, watermark, "
            "text, subtitles, overexposed, nudity, undressing, revealing clothing")
PART_FRAMES, FPS = 81, 16      # two parts = 161 frames = 10 s; RIFE doubles that to 32 fps

COMFY_COMMIT = "9d14e3326bcb3e7ada2afbd12ec6d19cd92c9935"
ROOT = "/tmp/studio"
COMFY = f"{ROOT}/ComfyUI"
OUT = "/kaggle/working"
API = "http://127.0.0.1:8188"
HF = "https://huggingface.co"
WAN22 = f"{HF}/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files"
WAN21 = f"{HF}/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files"
FLUX_FILE = "checkpoints/flux1-dev-fp8.safetensors"
MODELS = {
    FLUX_FILE: f"{HF}/Comfy-Org/flux1-dev/resolve/main/flux1-dev-fp8.safetensors",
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
UPSCALER_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
FAST_UPSCALER_URL = ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"
                     "realesr-general-x4v3.pth")
START = time.time()


def log(msg):
    print(f"[{(time.time() - START) / 60:5.1f} min] {msg}", flush=True)


def sh(*cmd):
    log("+ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def fetch(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sh("wget", "-q", "--tries=3", "-O", path + ".part", url)
    os.replace(path + ".part", path)


def api(path, data=None):
    req = urllib.request.Request(API + path, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            body = r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{path}: {e.read().decode()[:3000]}") from e
    return json.loads(body) if body else {}


def setup():
    os.makedirs(ROOT, exist_ok=True)
    if not os.path.isdir(COMFY):
        sh("git", "clone", "-q", "https://github.com/comfyanonymous/ComfyUI", COMFY)
        sh("git", "-C", COMFY, "checkout", "-q", COMFY_COMMIT)
    sh(sys.executable, "-m", "pip", "install", "-q", "-r", f"{COMFY}/requirements.txt")
    for rel, url in MODELS.items():
        if CFG["photo_url"] and rel == FLUX_FILE:
            continue
        if not os.path.exists(f"{COMFY}/models/{rel}"):
            fetch(url, f"{COMFY}/models/{rel}")


def start_server():
    out = open(f"{ROOT}/comfy.log", "w")
    proc = subprocess.Popen([sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188"],
                            cwd=COMFY, stdout=out, stderr=subprocess.STDOUT)
    for _ in range(180):
        if proc.poll() is not None:
            break
        try:
            api("/system_stats")
            return proc
        except OSError:
            time.sleep(2)
    raise RuntimeError("ComfyUI did not start:\n" + open(f"{ROOT}/comfy.log").read()[-3000:])


def run_graph(graph, label):
    begin = time.time()
    pid = api("/prompt", {"prompt": graph})["prompt_id"]
    while True:
        hist = api(f"/history/{pid}")
        if pid in hist:
            break
        if time.time() - begin > 2 * 3600:
            raise TimeoutError(f"{label} took more than 2 hours")
        time.sleep(5)
    entry = hist[pid]
    if entry.get("status", {}).get("status_str") != "success":
        raise RuntimeError(json.dumps(entry.get("status"))[-3000:])
    log(f"{label} done in {time.time() - begin:.0f}s")
    return [f"{COMFY}/output/{i['subfolder']}/{i['filename']}"
            for o in entry["outputs"].values() for i in o.get("images", [])]


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def flux_graph(width, height):
    return {
        "1": node("CheckpointLoaderSimple", ckpt_name="flux1-dev-fp8.safetensors"),
        "2": node("CLIPTextEncode", clip=["1", 1], text=CFG["prompt"]),
        "3": node("FluxGuidance", conditioning=["2", 0], guidance=3.5),
        "4": node("CLIPTextEncode", clip=["1", 1], text=""),
        "5": node("EmptySD3LatentImage", width=width * 3 // 2 // 16 * 16, height=height * 3 // 2 // 16 * 16,
                  batch_size=1),
        "6": node("KSampler", model=["1", 0], positive=["3", 0], negative=["4", 0], latent_image=["5", 0],
                  seed=int(CFG["seed"]), steps=20, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0),
        "7": node("VAEDecode", samples=["6", 0], vae=["1", 2]),
        "8": node("SaveImage", images=["7", 0], filename_prefix="photo"),
    }


def wan_graph(start_image, prompt, width, height, seed, prefix):
    """best: 6 steps, the first 2 without the speed LoRA (more motion). fast: 4 steps, all with it."""
    g = {
        "clip": node("CLIPLoader", clip_name="umt5_xxl_fp8_e4m3fn_scaled.safetensors", type="wan"),
        "vae": node("VAELoader", vae_name="wan_2.1_vae.safetensors"),
        "pos": node("CLIPTextEncode", clip=["clip", 0], text=prompt),
        "neg": node("CLIPTextEncode", clip=["clip", 0], text=NEGATIVE),
        "img": node("LoadImage", image=start_image),
        "i2v": node("WanImageToVideo", positive=["pos", 0], negative=["neg", 0], vae=["vae", 0],
                    start_image=["img", 0], width=width, height=height, length=PART_FRAMES, batch_size=1),
    }
    for n in ("high", "low"):
        g[f"unet_{n}"] = node("UNETLoader", unet_name=f"wan2.2_i2v_{n}_noise_14B_fp8_scaled.safetensors",
                              weight_dtype="default")
        g[f"lora_{n}"] = node("LoraLoaderModelOnly", model=[f"unet_{n}", 0], strength_model=1.0,
                              lora_name=f"wan2.2_i2v_lightx2v_4steps_lora_v1_{n}_noise.safetensors")
        g[f"shift_{n}"] = node("ModelSamplingSD3", model=[f"lora_{n}", 0], shift=5.0)
    g["shift_plain"] = node("ModelSamplingSD3", model=["unet_high", 0], shift=5.0)
    latent = ["i2v", 2]
    if CFG["quality"] == "fast":
        steps, stages = 4, (("s2", "shift_high", 1.0, 0, 2), ("s3", "shift_low", 1.0, 2, 4))
    else:
        steps, stages = 6, (("s1", "shift_plain", 3.5, 0, 2), ("s2", "shift_high", 1.0, 2, 3),
                            ("s3", "shift_low", 1.0, 3, 6))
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


def interpolate(frames, chunk=16):
    """Double the frame rate with RIFE. Small overlapping chunks keep RAM use low."""
    smooth = []
    for first in range(0, len(frames) - 1, chunk):
        part = frames[first:first + chunk + 1]
        graph = {"m": node("FrameInterpolationModelLoader", model_name="rife_v4.26.safetensors")}
        batch = None
        for i, path in enumerate(part):
            graph[f"l{i}"] = node("LoadImage", image=os.path.relpath(path, f"{COMFY}/input"))
            if batch is None:
                batch = [f"l{i}", 0]
            else:
                graph[f"b{i}"] = node("ImageBatch", image1=batch, image2=[f"l{i}", 0])
                batch = [f"b{i}", 0]
        graph["r"] = node("FrameInterpolate", interp_model=["m", 0], images=batch, multiplier=2)
        graph["s"] = node("SaveImage", images=["r", 0], filename_prefix=f"smooth{first:04d}")
        got = run_graph(graph, f"smoothing frames {first + 1}-{first + len(part)}") or []
        smooth += got[1:] if first else got      # chunks share one frame
    return smooth


def upscale(frame_paths, weights, out_dir, size, tile=512, pad=16):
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
        for n in range(slot, len(frame_paths), len(devices)):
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
            ImageOps.fit(frame, size, Image.LANCZOS).save(done[n], compress_level=1)
            if n % 40 < len(devices):
                log(f"upscaled frame {n + 1}/{len(frame_paths)}")

    with ThreadPoolExecutor(len(devices)) as pool:
        list(pool.map(worker, range(len(devices))))
    return done


def encode(frame_dir, fps, target):
    """frame_dir holds 00000.png, 00001.png, ..."""
    sh("ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{frame_dir}/%05d.png",
       "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", target)


def get_upscaler():
    path = f"{ROOT}/upscale/RealESRGAN_x2plus.pth"
    if not os.path.exists(path):
        fetch(UPSCALER_URL, path)
    return path


def run_upscale():
    from PIL import Image

    sh(sys.executable, "-m", "pip", "install", "-q", "spandrel")
    fetch(CFG["video_url"], f"{ROOT}/source.mp4")
    os.makedirs(f"{ROOT}/src", exist_ok=True)
    sh("ffmpeg", "-y", "-loglevel", "error", "-i", f"{ROOT}/source.mp4", "-start_number", "0",
       f"{ROOT}/src/%05d.png")
    frames = sorted(glob.glob(f"{ROOT}/src/*.png"))
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=r_frame_rate", "-of", "csv=p=0", f"{ROOT}/source.mp4"],
                           capture_output=True, text=True, check=True)
    w, h = Image.open(frames[0]).size
    k = 3840 / max(w, h)            # long side becomes 3840
    fetch(FAST_UPSCALER_URL, f"{ROOT}/upscale/general.pth")
    upscale(frames, f"{ROOT}/upscale/general.pth", f"{ROOT}/up", (round(w * k / 2) * 2, round(h * k / 2) * 2))
    encode(f"{ROOT}/up", probe.stdout.strip().strip(","), f"{ROOT}/silent.mp4")
    sh("ffmpeg", "-y", "-loglevel", "error", "-i", f"{ROOT}/silent.mp4", "-i", f"{ROOT}/source.mp4",
       "-map", "0:v:0", "-map", "1:a?", "-c", "copy", f"{OUT}/video_4k.mp4")


def prepare_start(source, width, height, name):
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    ImageOps.fit(img, (width, height), Image.LANCZOS, centering=(0.5, 0.35)).save(f"{COMFY}/input/{name}")


def run_generate():
    (width, height), out_size = SIZES[CFG["aspect"]]
    parts = 1 if str(CFG.get("duration", "10")) == "5" else 2
    setup()
    upscaler = get_upscaler()
    photo_mode = bool(CFG["photo_url"])
    if photo_mode:
        prompts = [PHOTO_MOTIONS[CFG["motion"]], PHOTO_MOTIONS[CFG["motion2"]]][:parts]
    else:
        base = CFG["prompt"]
        prompts = [base + ", clear natural motion, cinematic camera movement"]
        if parts > 1:
            prompts.append((CFG["prompt2"] or base) + ", the action continues smoothly, cinematic camera movement")
    server = start_server()
    try:
        if photo_mode:
            fetch(CFG["photo_url"], f"{ROOT}/reference")
            source = f"{ROOT}/reference"
        else:
            source = run_graph(flux_graph(width, height), "Flux photo")[0]
            api("/free", {"unload_models": True, "free_memory": True})
        prepare_start(source, width, height, "start.png")
        os.makedirs(f"{COMFY}/input/all", exist_ok=True)
        frames, start = [], "start.png"
        for part, prompt in enumerate(prompts):
            got = run_graph(wan_graph(start, prompt, width, height, int(CFG["seed"]) + part, f"part{part}"),
                            f"video part {part + 1}/{parts}")
            if part:
                got = got[1:]      # first frame repeats the previous part's last frame
            for p in got:
                target = f"{COMFY}/input/all/{len(frames):05d}.png"
                os.replace(p, target)
                frames.append(target)
            start = os.path.relpath(frames[-1], f"{COMFY}/input")
            if part == 0 and parts > 1:
                encode(f"{COMFY}/input/all", FPS, f"{OUT}/video_part1.mp4")
                log("saved early 5s backup: video_part1.mp4")
        api("/free", {"unload_models": True, "free_memory": True})
        smooth = interpolate(frames)
    except Exception:
        print(open(f"{ROOT}/comfy.log").read()[-5000:])
        raise
    finally:
        server.terminate()
        server.wait(timeout=60)
    upscale(smooth, upscaler, f"{ROOT}/hd", out_size)
    encode(f"{ROOT}/hd", FPS * 2, f"{OUT}/video.mp4")
    sh("ffmpeg", "-y", "-loglevel", "error", "-i", f"{ROOT}/hd/00000.png", "-q:v", "3", f"{OUT}/poster.jpg")


def main():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU. Kaggle: GPU T4 x2 with Internet on.")
    run_upscale() if CFG["mode"] == "upscale" else run_generate()
    log("finished: " + ", ".join(sorted(os.listdir(OUT))))


if __name__ == "__main__":
    main()
