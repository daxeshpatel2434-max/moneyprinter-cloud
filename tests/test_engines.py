import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import flow_director  # noqa: E402
import kaggle_video  # noqa: E402
import premium_video  # noqa: E402


class PremiumTests(unittest.TestCase):
    def test_segments(self) -> None:
        self.assertEqual(premium_video.split_into_segments(5), ["5"])
        self.assertEqual(premium_video.split_into_segments(10), ["10"])
        self.assertEqual(premium_video.split_into_segments(15), ["10", "5"])
        self.assertEqual(premium_video.split_into_segments(7), ["10"])
        self.assertEqual(premium_video.split_into_segments(3), ["5"])

    def test_requires_key(self) -> None:
        with mock.patch.dict("os.environ", {"FAL_KEY": ""}):
            with self.assertRaises(RuntimeError):
                premium_video.fal_clip(
                    prompt="x", image_path=None, seconds="5", aspect="9:16",
                    negative_prompt="", dest=Path("x.mp4"),
                )


class KaggleTests(unittest.TestCase):
    def test_kernel_source_embeds_jobs(self) -> None:
        payload = kaggle_video.build_job_payload([{"index": 1, "prompt": "p", "duration": 5}], model="ltx", aspect="9:16")
        src = kaggle_video.render_kernel_source(payload)
        self.assertNotIn("__JOBS_B64__", src)
        import re

        b64 = re.search(r'b64decode\("([^"]+)"\)', src).group(1)
        decoded = json.loads(base64.b64decode(b64))
        self.assertEqual(decoded["width"], 512)
        self.assertEqual(decoded["height"], 896)
        self.assertEqual(decoded["jobs"][0]["prompt"], "p")
        compile(src, "kernel.py", "exec")

    def test_parse_status(self) -> None:
        self.assertEqual(kaggle_video.parse_status('has status "KernelWorkerStatus.COMPLETE"'), "complete")
        self.assertEqual(kaggle_video.parse_status('has status "KernelWorkerStatus.RUNNING"'), "running")
        self.assertEqual(kaggle_video.parse_status('has status "KernelWorkerStatus.ERROR"'), "error")
        self.assertEqual(kaggle_video.parse_status('has status "KernelWorkerStatus.QUEUED"'), "queued")

    def test_metadata(self) -> None:
        meta = kaggle_video.kernel_metadata("someone")
        self.assertEqual(meta["id"], "someone/moneyprinter-gpu-worker")
        self.assertEqual(meta["enable_gpu"], "true")

    def test_missing_credentials(self) -> None:
        with mock.patch.dict("os.environ", {"KAGGLE_USERNAME": "", "KAGGLE_KEY": ""}):
            with self.assertRaises(RuntimeError):
                kaggle_video.run_kaggle_jobs([{"index": 1}], Path(tempfile.gettempdir()))

    def test_wait_for_kernel_queue_timeout_mentions_colab(self) -> None:
        import subprocess

        now = [1000.0]

        def fake_kaggle(*args, timeout=60):
            return subprocess.CompletedProcess(args, 0, 'has status "KernelWorkerStatus.QUEUED"', "")

        def fake_sleep(sec):
            now[0] += 600.0

        with mock.patch.object(kaggle_video, "_kaggle", side_effect=fake_kaggle), \
             mock.patch.object(kaggle_video.time, "time", side_effect=lambda: now[0]), \
             mock.patch.object(kaggle_video.time, "sleep", side_effect=fake_sleep):
            last, saw_running, reason = kaggle_video.wait_for_kernel(
                "u/s", max_wait_min=90, queue_timeout_min=30, poll_sec=30, initial_sleep=0
            )
        self.assertEqual(last, "queued")
        self.assertFalse(saw_running)
        self.assertIn("30 minutes", reason)
        self.assertIn("Colab", reason)

    def test_wait_for_kernel_run_timeout_starts_after_running(self) -> None:
        import subprocess

        now = [0.0]
        responses = [
            'has status "KernelWorkerStatus.QUEUED"',   # t=0
            'has status "KernelWorkerStatus.QUEUED"',   # t=20m (still within 30m queue)
            'has status "KernelWorkerStatus.RUNNING"',  # t=25m (run_deadline = 25m + 90m = 115m)
            'has status "KernelWorkerStatus.RUNNING"',  # t=105m (80m running < 90m, must continue!)
            'has status "KernelWorkerStatus.COMPLETE"', # t=110m (85m running, finishes cleanly!)
        ]
        times = [0.0, 20 * 60, 25 * 60, 105 * 60, 110 * 60]
        idx = [0]

        def fake_kaggle(*args, timeout=60):
            out = responses[min(idx[0], len(responses) - 1)]
            idx[0] += 1
            return subprocess.CompletedProcess(args, 0, out, "")

        def fake_sleep(sec):
            now[0] = times[min(idx[0], len(times) - 1)]

        with mock.patch.object(kaggle_video, "_kaggle", side_effect=fake_kaggle), \
             mock.patch.object(kaggle_video.time, "time", side_effect=lambda: now[0]), \
             mock.patch.object(kaggle_video.time, "sleep", side_effect=fake_sleep):
            last, saw_running, reason = kaggle_video.wait_for_kernel(
                "u/s", max_wait_min=90, queue_timeout_min=30, poll_sec=30, initial_sleep=0
            )
        self.assertEqual(last, "complete")
        self.assertTrue(saw_running)
        self.assertEqual(reason, "")

    def test_run_studio_build_config_duration_and_missing_photo(self) -> None:
        import run_studio

        cfg = run_studio.build_config({"STUDIO_DURATION": "5", "STUDIO_QUALITY": "fast"})
        self.assertEqual(cfg["duration"], "5")
        self.assertEqual(cfg["quality"], "fast")
        with self.assertRaises(SystemExit):
            run_studio.build_config({
                "STUDIO_PHOTO": "does_not_exist_12345.jpg",
                "GITHUB_REPOSITORY": "o/r",
                "GITHUB_SHA": "abc",
            })


class EngineWiringTests(unittest.TestCase):
    def test_engine_wants_ai(self) -> None:
        root = Path(".")
        S = flow_director.SceneSpec
        self.assertFalse(flow_director.engine_wants_ai(S(index=1, visual_source="stock_exact"), root))
        self.assertTrue(flow_director.engine_wants_ai(S(index=1, visual_source="ai_keyframe_i2v"), root))
        self.assertTrue(flow_director.engine_wants_ai(S(index=1, visual_source="ugc_asset", ugc_asset="a.png"), root))
        self.assertFalse(flow_director.engine_wants_ai(S(index=1, visual_source="ugc_asset", ugc_asset="a.mp4"), root))

    def test_scene_start_image_prefers_previous_frame_when_linked(self) -> None:
        S = flow_director.SceneSpec
        prev = Path("prev.jpg")
        linked = S(index=2, visual_source="ugc_asset", ugc_asset="a.png", continue_from_prev=True)
        self.assertEqual(flow_director.scene_start_image(linked, Path("."), prev), prev)
        with mock.patch.object(flow_director.hf_ai_video, "resolve_input_image", return_value=Path("a.png")):
            first = S(index=1, visual_source="ugc_asset", ugc_asset="a.png")
            self.assertEqual(flow_director.scene_start_image(first, Path("."), None), Path("a.png"))
        self.assertIsNone(flow_director.scene_start_image(S(index=1), Path("."), None))


@unittest.skipUnless(__import__("shutil").which("ffmpeg"), "ffmpeg required")
class ProduceSceneEngineTests(unittest.TestCase):
    def _make_clip(self, path: Path, seconds: float) -> None:
        import subprocess

        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=480x854:rate=24",
             "-t", str(seconds), "-pix_fmt", "yuv420p", str(path)],
            check=True,
        )

    def _prepared(self, **spec_kw):
        spec = flow_director.SceneSpec(index=1, visual_prompt="a dancer", **spec_kw)
        return flow_director.PreparedScene(spec=spec, audio_path=Path("none.wav"), audio_duration=0.0, scene_duration=6.0)

    def _produce(self, tmp: Path, ps, **kw):
        return flow_director.produce_scene_video(
            ps, aspect="9:16", width=540, height=960, hf_token=None, pixabay_key="", pexels_key="",
            repo_root=tmp, tail_pad_sec=0.0, work_dir=tmp, **kw,
        )

    def test_kaggle_precomputed_clip_is_fitted_to_scene_length(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            src = tmp / "clip_1.mp4"
            self._make_clip(src, 4.0)
            out = self._produce(tmp, self._prepared(), engine="kaggle", precomputed=src)
            self.assertAlmostEqual(flow_director.probe_duration(out), 6.0, delta=0.3)

    def test_premium_engine_uses_fal_clip(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            calls = []

            def fake_scene(**kw):
                calls.append(kw)
                self._make_clip(kw["output_path"], 6.0)
                return kw["output_path"]

            with mock.patch.object(flow_director.premium_video, "generate_premium_scene", side_effect=fake_scene):
                out = self._produce(tmp, self._prepared(), engine="premium")
            self.assertEqual(len(calls), 1)
            self.assertAlmostEqual(flow_director.probe_duration(out), 6.0, delta=0.3)

    def test_premium_failure_falls_back_to_free_chain(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)

            def free_chain(**kw):
                self._make_clip(kw["output_path"], 6.0)
                return kw["output_path"]

            with mock.patch.object(flow_director.premium_video, "generate_premium_scene", side_effect=RuntimeError("no FAL_KEY")), \
                 mock.patch.object(flow_director, "generate_chained_ai_clip", side_effect=free_chain) as chain:
                out = self._produce(tmp, self._prepared(), engine="premium")
            self.assertEqual(chain.call_count, 1)
            self.assertTrue(out.is_file())


if __name__ == "__main__":
    unittest.main()


def test_voice_for_text_hinglish_uses_indian_english_voice():
    from scripts import flow_director as fd

    assert fd.voice_for_text("hi-IN-SwaraNeural", "Kaise ho aap sab?") == "en-IN-NeerjaNeural"
    assert fd.voice_for_text("hi-IN-MadhurNeural", "Hello guys") == "en-IN-PrabhatNeural"
    assert fd.voice_for_text("hi-IN-SwaraNeural", "\u0915\u0948\u0938\u0947 \u0939\u094b") == "hi-IN-SwaraNeural"
    assert fd.voice_for_text("en-IN-NeerjaNeural", "Hello") == "en-IN-NeerjaNeural"


def test_kaggle_push_tries_accelerator_then_plain(monkeypatch, tmp_path):
    from scripts import kaggle_video as kv
    import subprocess

    calls = []

    def fake(*args, timeout=300):
        calls.append(args)
        if "--accelerator" in args:
            return subprocess.CompletedProcess(args, 1, "", "400 Client Error: Bad Request")
        return subprocess.CompletedProcess(args, 0, "Kernel version 1 successfully pushed", "")

    monkeypatch.setattr(kv, "_kaggle", fake)
    assert kv.push_kernel(tmp_path).returncode == 0
    assert len(calls) == 2


def test_kaggle_push_failure_mentions_phone_verification(monkeypatch, tmp_path):
    from scripts import kaggle_video as kv
    import subprocess, pytest

    monkeypatch.setattr(kv, "_kaggle", lambda *a, timeout=300: subprocess.CompletedProcess(a, 1, "", "400 Client Error"))
    with pytest.raises(RuntimeError, match="phone"):
        kv.push_kernel(tmp_path)


def test_retry_hint_parsed_from_quota_message():
    from scripts import hf_ai_video as hv

    hv.RETRY_HINT = ""
    hv.note_retry_hint("You have exceeded your free ZeroGPU quota (105s requested vs. 54s left). Try again in 0:32:43.")
    assert hv.RETRY_HINT == "0:32:43"


def test_default_voice_is_valid_edge_tts_name():
    from scripts import flow_director as fd

    for lang in ("en", "hi"):
        v = fd.resolve_voice(lang, "")
        assert not v.endswith("-Female") and not v.endswith("-Male")
    assert fd.pick_voice("en", "", "auto", "Chintu and Diya at the table") == "en-IN-NeerjaNeural"


def test_voice_polish_filter_runs_in_ffmpeg(tmp_path):
    import shutil, subprocess
    from scripts import flow_director as fd

    if not shutil.which("ffmpeg"):
        return
    out = tmp_path / "o.wav"
    r = subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=f=220:d=2", "-af",
         f"{fd.VOICE_POLISH_FILTER},apad,atrim=0:3,asetpts=PTS-STARTPTS", "-ar", "44100", "-ac", "2", str(out)],
        capture_output=True,
    )
    assert r.returncode == 0 and out.stat().st_size > 1000
