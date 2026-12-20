"""Unit tests for config generation and headless CLI command building."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import generate_config  # noqa: E402
import run_generator  # noqa: E402


class TestGenerateConfig(unittest.TestCase):
    def test_standalone_config_is_valid_toml_and_sets_expected_keys(self) -> None:
        text = generate_config.generate_config_text(
            gemini_api_key="test-gemini-key",
            pexels_api_key="test-pexels-key",
        )
        data = tomllib.loads(text)
        app = data["app"]
        self.assertEqual(app["llm_provider"], "gemini")
        self.assertEqual(app["gemini_api_key"], "test-gemini-key")
        self.assertEqual(app["gemini_model_name"], "gemini-3.5-flash-lite")
        self.assertEqual(app["video_source"], "pexels")
        self.assertEqual(app["pexels_api_keys"], ["test-pexels-key"])
        self.assertEqual(app["subtitle_provider"], "edge")

    def test_pixabay_fallback_when_pexels_not_set(self) -> None:
        text = generate_config.generate_config_text(
            gemini_api_key="test-gemini-key",
            pixabay_api_key="pix-1, pix-2",
        )
        data = tomllib.loads(text)
        app = data["app"]
        self.assertEqual(app["video_source"], "pixabay")
        self.assertEqual(app["pixabay_api_keys"], ["pix-1", "pix-2"])
        self.assertEqual(app["pexels_api_keys"], [])

    def test_coverr_fallback_when_only_coverr_set(self) -> None:
        text = generate_config.generate_config_text(
            gemini_api_key="test-gemini-key",
            coverr_api_key="cov-key",
        )
        data = tomllib.loads(text)
        app = data["app"]
        self.assertEqual(app["video_source"], "coverr")
        self.assertEqual(app["coverr_api_keys"], ["cov-key"])

    def test_template_patch_preserves_other_sections_and_rotates_keys(self) -> None:
        sample_template = (
            'log_level = "DEBUG"\n'
            "\n"
            "[app]\n"
            'video_source = "pixabay"\n'
            "pexels_api_keys = []\n"
            "pixabay_api_keys = []\n"
            "coverr_api_keys = []\n"
            'llm_provider = "moonshot"\n'
            'gemini_api_key = ""\n'
            'gemini_model_name = ""\n'
            'subtitle_provider = "whisper"\n'
            "edge_tts_timeout = 10\n"
            "tls_verify = true\n"
            'unrelated_setting = "keep-me"\n'
            "\n"
            "[ui]\n"
            "bgm_volume = 0.2\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            template = Path(tmpdir) / "config.example.toml"
            template.write_text(sample_template, encoding="utf-8")

            text = generate_config.generate_config_text(
                gemini_api_key='key-with-"quote"\\slash',
                pexels_api_key="pexels-1, pexels-2",
                template_path=template,
            )

        data = tomllib.loads(text)
        app = data["app"]
        self.assertEqual(app["gemini_api_key"], 'key-with-"quote"\\slash')
        self.assertEqual(app["pexels_api_keys"], ["pexels-1", "pexels-2"])
        self.assertEqual(app["llm_provider"], "gemini")
        self.assertEqual(app["gemini_model_name"], "gemini-3.5-flash-lite")
        self.assertEqual(app["video_source"], "pexels")
        self.assertEqual(app["subtitle_provider"], "edge")
        self.assertEqual(app["unrelated_setting"], "keep-me")
        self.assertEqual(data["ui"]["bgm_volume"], 0.2)

    def test_missing_secrets_fail_loudly(self) -> None:
        with self.assertRaises(ValueError):
            generate_config.generate_config_text(gemini_api_key="", pexels_api_key="abc")
        with self.assertRaises(ValueError):
            generate_config.generate_config_text(gemini_api_key="abc")

    def test_cli_invocation_writes_file_and_masks_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "config.toml"
            env = os.environ.copy()
            env["GEMINI_API_KEY"] = "super-secret-gemini-value"
            env["PIXABAY_API_KEY"] = "super-secret-pixabay-value"
            env.pop("PEXELS_API_KEY", None)
            env.pop("COVERR_API_KEY", None)
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "generate_config.py"), "--output", str(out_path)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertNotIn("super-secret-gemini-value", proc.stdout)
            self.assertNotIn("super-secret-pixabay-value", proc.stdout)
            self.assertIn("video_source      = pixabay", proc.stdout)
            parsed = tomllib.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["app"]["video_source"], "pixabay")
            self.assertEqual(parsed["app"]["pixabay_api_keys"], ["super-secret-pixabay-value"])


class TestRunGenerator(unittest.TestCase):
    def test_hindi_viral_pop_and_devanagari_font(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mpt_dir = Path(tmpdir)
            fonts_dir = mpt_dir / "resource" / "fonts"
            fonts_dir.mkdir(parents=True)
            (fonts_dir / "NotoSansDevanagari-Regular.ttf").write_bytes(b"font")

            cmd = run_generator.build_cli_command(
                mpt_dir=mpt_dir,
                task_id="12345678-1234-5678-1234-567812345678",
                video_topic="अंतरिक्ष के रोचक तथ्य",
                video_language="hi",
                voice_name="",
                video_aspect="9:16",
                video_source="pixabay",
                subtitle_enabled=True,
                subtitle_style="viral_pop",
                video_transition="zoom-in",
            )
            self.assertIn("hi-IN", cmd)
            self.assertIn("hi-IN-MadhurNeural", cmd)
            self.assertIn("NotoSansDevanagari-Regular.ttf", cmd)
            self.assertIn("pixabay", cmd)
            self.assertIn("--subtitle-enabled", cmd)
            self.assertIn("word_by_word", cmd)
            self.assertIn("pop_spring", cmd)
            self.assertIn("zoom-in", cmd)
            self.assertIn("random", cmd)

    def test_explicit_voice_must_match_language(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cmd = run_generator.build_cli_command(
                mpt_dir=Path(tmpdir),
                task_id="12345678-1234-5678-1234-567812345678",
                video_topic="Hindi narration",
                video_language="hi",
                voice_name="en-AU-NatashaNeural-Female",
            )
        voice_index = cmd.index("--voice-name") + 1
        self.assertEqual(cmd[voice_index], "hi-IN-MadhurNeural")
        self.assertEqual(
            run_generator.resolve_voice_name("hi", "hi-IN-SwaraNeural"),
            "hi-IN-SwaraNeural",
        )

    def test_cc_disabled_and_bgm_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mpt_dir = Path(tmpdir)
            cmd = run_generator.build_cli_command(
                mpt_dir=mpt_dir,
                task_id="12345678-1234-5678-1234-567812345678",
                video_topic="Clean b-roll reel",
                video_language="en",
                voice_name="en-AU-NatashaNeural-Female",
                video_aspect="9:16",
                video_source="pixabay",
                subtitle_enabled=False,
                bgm_enabled=False,
            )
            self.assertIn("--no-subtitle-enabled", cmd)
            self.assertNotIn("--subtitle-enabled", cmd)
            self.assertIn("none", cmd)
            self.assertIn("--bgm-type", cmd)

    def test_ugc_local_photos_and_exact_terms(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            mpt_dir = root / "mpt"
            mpt_dir.mkdir()
            ugc_dir = root / "assets" / "ugc"
            ugc_dir.mkdir(parents=True)
            photo = ugc_dir / "product.jpg"
            photo.write_bytes(b"jpg")

            cmd = run_generator.build_cli_command(
                mpt_dir=mpt_dir,
                task_id="12345678-1234-5678-1234-567812345678",
                video_topic="Ignored",
                video_language="en",
                video_aspect="9:16",
                repo_root=root,
                extra_options={
                    "use_ugc": True,
                    "ugc_files": ["product.jpg"],
                    "image_motion": "zoom",
                    "video_concat_mode": "sequential",
                    "video_script": "This product changed my morning routine.",
                    "subtitle_background_enabled": True,
                    "rounded_subtitle_background": True,
                },
            )
            self.assertIn("local", cmd)
            self.assertIn("--video-materials", cmd)
            self.assertIn("--image-motion", cmd)
            self.assertIn("zoom", cmd)
            self.assertIn("--video-concat-mode", cmd)
            self.assertIn("sequential", cmd)
            self.assertIn("--video-script", cmd)
            self.assertNotIn("--video-subject", cmd)
            self.assertIn("--rounded-subtitle-background", cmd)

            stock_cmd = run_generator.build_cli_command(
                mpt_dir=mpt_dir,
                task_id="12345678-1234-5678-1234-567812345678",
                video_topic="Car reel",
                video_language="en",
                video_aspect="9:16",
                video_source="pixabay",
                extra_options={
                    "video_terms": "black sports car, night drift, smoke wheels",
                },
            )
            self.assertIn("--video-terms", stock_cmd)
            self.assertIn("black sports car, night drift, smoke wheels", stock_cmd)

    def test_english_explicit_voice_reads_source_from_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mpt_dir = Path(tmpdir)
            fonts_dir = mpt_dir / "resource" / "fonts"
            fonts_dir.mkdir(parents=True)
            (fonts_dir / "BeVietnamPro-Bold.ttf").write_bytes(b"font")
            (mpt_dir / "config.toml").write_text(
                '[app]\nvideo_source = "pixabay"\n',
                encoding="utf-8",
            )

            cmd = run_generator.build_cli_command(
                mpt_dir=mpt_dir,
                task_id="12345678-1234-5678-1234-567812345678",
                video_topic="Space facts",
                video_language="en",
                voice_name="en-AU-NatashaNeural-Female",
                video_aspect="16:9",
            )
            self.assertIn("en-US", cmd)
            self.assertIn("en-AU-NatashaNeural-Female", cmd)
            self.assertIn("BeVietnamPro-Bold.ttf", cmd)
            self.assertIn("pixabay", cmd)
            self.assertIn("16:9", cmd)


if __name__ == "__main__":
    unittest.main()
