"""Unit tests for Hugging Face ZeroGPU AI video helper."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import hf_ai_video  # noqa: E402


class TestHfAiVideo(unittest.TestCase):
    def test_dimensions_and_duration_clamping(self) -> None:
        self.assertEqual(hf_ai_video.resolve_dimensions("9:16"), (576, 1024))
        self.assertEqual(hf_ai_video.resolve_dimensions("16:9"), (1024, 576))
        self.assertEqual(hf_ai_video.resolve_dimensions("1:1"), (768, 768))
        self.assertEqual(hf_ai_video.resolve_ltx_dimensions("9:16"), (512, 704))
        self.assertEqual(hf_ai_video.clamp_duration("10"), 5.0)
        self.assertEqual(hf_ai_video.clamp_duration("0.5"), 2.0)
        self.assertEqual(hf_ai_video.clamp_duration("invalid", default=4.0), 4.0)
        self.assertEqual(hf_ai_video.clamp_num_clips("20"), 12)
        self.assertEqual(hf_ai_video.clamp_num_clips("0"), 1)
        self.assertEqual(hf_ai_video.clamp_num_clips("bad", default=2), 2)

    def test_grounded_prompt_and_image_extraction(self) -> None:
        grounded = hf_ai_video.build_grounded_visual_prompt("  Red sports car drifting in rain  ")
        self.assertTrue(grounded.startswith("Red sports car drifting in rain"))
        self.assertIn("no on-screen text", grounded)
        self.assertEqual(
            hf_ai_video.extract_image_path(({"path": "/tmp/keyframe.png"}, 42)),
            "/tmp/keyframe.png",
        )

    def test_split_scene_prompts(self) -> None:
        self.assertEqual(
            hf_ai_video.split_scene_prompts("scene A\n---\nscene B", 4),
            ["scene A", "scene B", "scene A", "scene B"],
        )
        self.assertEqual(
            hf_ai_video.split_scene_prompts("only one prompt", 3),
            ["only one prompt", "only one prompt", "only one prompt"],
        )

    def test_provider_chain_prefers_wan22_for_image_to_video(self) -> None:
        i2v = [name for name, _ in hf_ai_video.select_provider_chain(True)]
        t2v = [name for name, _ in hf_ai_video.select_provider_chain(False)]
        self.assertEqual(i2v[0], "zerogpu-aoti/wan2-2-fp8da-aoti-faster")
        self.assertEqual(t2v[0], "multimodalart/wan2-1-fast")

    def test_read_hf_token_cleans_paste_mistakes(self) -> None:
        import os
        from unittest import mock

        for raw in ('"hf_abc123"\n', "HF_TOKEN=hf_abc123", "Bearer hf_abc123 ", "  hf_abc123  "):
            with mock.patch.dict(os.environ, {"HF_TOKEN": raw}):
                self.assertEqual(hf_ai_video.read_hf_token(), "hf_abc123")
        with mock.patch.dict(os.environ, {"HF_TOKEN": ""}):
            self.assertIsNone(hf_ai_video.read_hf_token())

    def test_svd_is_opt_in_only(self) -> None:
        import os
        from unittest import mock

        with mock.patch.dict(os.environ, {"HF_ALLOW_SVD": ""}):
            names = [n for n, _ in hf_ai_video.select_provider_chain(True)]
        self.assertNotIn("wangfuyun/AnimateLCM-SVD", names)
        with mock.patch.dict(os.environ, {"HF_ALLOW_SVD": "1"}):
            names = [n for n, _ in hf_ai_video.select_provider_chain(True)]
        self.assertEqual(names[-1], "wangfuyun/AnimateLCM-SVD")

    def test_shorter_duration_for_quota(self) -> None:
        msg = "You have exceeded your ZeroGPU quota (105s requested vs. 101s left). Try again in 23:57:24."
        self.assertEqual(hf_ai_video.shorter_duration_for_quota(msg, 5.0), 4.5)
        low = "exceeded your ZeroGPU quota (105s requested vs. 36s left)"
        self.assertIsNone(hf_ai_video.shorter_duration_for_quota(low, 5.0))
        self.assertIsNone(hf_ai_video.shorter_duration_for_quota("RuntimeError", 5.0))

    def test_quota_error_retries_shorter_then_stops_chain(self) -> None:
        from unittest import mock

        durations: list[float] = []

        def fake_wan(**kw):
            durations.append(kw["duration"])
            raise RuntimeError("You have exceeded your ZeroGPU quota (105s requested vs. 101s left).")

        hf_ai_video.QUOTA_EXHAUSTED = False
        chain = [("wan", fake_wan), ("other", lambda **kw: (_ for _ in ()).throw(AssertionError("must not run")))]
        with mock.patch.object(hf_ai_video, "select_provider_chain", return_value=chain):
            with self.assertRaises(RuntimeError):
                hf_ai_video.generate_single_clip(
                    prompt="x", width=576, height=1024, duration=5.0, negative_prompt="",
                    input_image=Path("a.png"), hf_token=None, seed=1,
                )
            self.assertEqual(durations, [5.0, 4.5])
            self.assertTrue(hf_ai_video.QUOTA_EXHAUSTED)
            with self.assertRaises(RuntimeError):
                hf_ai_video.generate_single_clip(
                    prompt="x", width=576, height=1024, duration=5.0, negative_prompt="",
                    input_image=Path("a.png"), hf_token=None, seed=1,
                )
            self.assertEqual(len(durations), 2)
        hf_ai_video.QUOTA_EXHAUSTED = False

    def test_check_hf_token_missing(self) -> None:
        self.assertEqual(hf_ai_video.check_hf_token(None), "missing")
        self.assertEqual(hf_ai_video.check_hf_token(""), "missing")

    def test_keyframe_failure_reuses_previous_frame_instead_of_crashing(self) -> None:
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            prev = work / "prev.jpg"
            prev.write_bytes(b"x")
            out = work / "clip.mp4"
            with mock.patch.object(hf_ai_video, "generate_keyframe_image", side_effect=RuntimeError("quota")), \
                 mock.patch.object(hf_ai_video, "render_ken_burns_clip", return_value=out) as kb:
                result = hf_ai_video.generate_scene_clip(
                    prompt="a woman drinks chai", width=576, height=1024, duration=3.0,
                    negative_prompt="", input_image=None, hf_token=None, seed=1,
                    work_dir=work, output_path=out, fallback_image=prev,
                )
            self.assertEqual(result, out)
            self.assertEqual(kb.call_args.kwargs["image_path"], prev)
            self.assertTrue(hf_ai_video.LAST_CLIP_USED_FALLBACK)
            with mock.patch.object(hf_ai_video, "generate_keyframe_image", side_effect=RuntimeError("quota")):
                with self.assertRaises(RuntimeError):
                    hf_ai_video.generate_scene_clip(
                        prompt="x", width=576, height=1024, duration=3.0, negative_prompt="",
                        input_image=None, hf_token=None, seed=1, work_dir=work, output_path=out,
                    )

    def test_extract_video_path_variants(self) -> None:
        self.assertEqual(hf_ai_video.extract_video_path("/tmp/out.mp4"), "/tmp/out.mp4")
        self.assertEqual(
            hf_ai_video.extract_video_path({"video": "/tmp/nested.mp4"}),
            "/tmp/nested.mp4",
        )
        self.assertEqual(
            hf_ai_video.extract_video_path(({"video": {"path": "/tmp/tuple.mp4"}}, 42)),
            "/tmp/tuple.mp4",
        )
        with self.assertRaises(ValueError):
            hf_ai_video.extract_video_path({"empty": None})

    def test_resolve_input_image_blocks_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ugc = root / "assets" / "ugc"
            ugc.mkdir(parents=True)
            img = ugc / "hero.png"
            img.write_bytes(b"png")

            self.assertEqual(hf_ai_video.resolve_input_image(root, "hero.png"), img.resolve())
            self.assertIsNone(hf_ai_video.resolve_input_image(root, ""))
            # Path traversal stripped to basename and checked inside assets/ugc/.
            self.assertEqual(hf_ai_video.resolve_input_image(root, "../../hero.png"), img.resolve())

    def test_make_client_supports_token_and_hf_token(self) -> None:
        import sys
        import types
        from unittest.mock import patch

        calls: list[tuple[str, dict]] = []

        class NewClient:
            def __init__(self, src: str, token: str | None = None):
                calls.append((src, {"token": token}))

        class OldClient:
            def __init__(self, src: str, hf_token: str | None = None):
                calls.append((src, {"hf_token": hf_token}))

        fake_mod = types.ModuleType("gradio_client")
        fake_mod.Client = NewClient
        with patch.dict(sys.modules, {"gradio_client": fake_mod}):
            hf_ai_video._make_client("org/space", "hf_abc")
        self.assertEqual(calls[-1], ("org/space", {"token": "hf_abc"}))

        fake_mod.Client = OldClient
        with patch.dict(sys.modules, {"gradio_client": fake_mod}):
            hf_ai_video._make_client("org/space", "hf_xyz")
        self.assertEqual(calls[-1], ("org/space", {"hf_token": "hf_xyz"}))

    def test_anti_blur_negative_prompt_and_full_hd(self) -> None:
        neg = hf_ai_video.DEFAULT_NEGATIVE_PROMPT.lower()
        for term in ("motion blur", "ghosting", "smeared motion", "frame blending", "face drift"):
            self.assertIn(term, neg)
        self.assertEqual(hf_ai_video.resolve_full_hd_dimensions("9:16"), (1080, 1920))
        self.assertEqual(hf_ai_video.resolve_full_hd_dimensions("16:9"), (1920, 1080))
        self.assertEqual(hf_ai_video.resolve_full_hd_dimensions("1:1"), (1080, 1080))


if __name__ == "__main__":
    unittest.main()
