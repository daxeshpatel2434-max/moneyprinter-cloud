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
        self.assertEqual(hf_ai_video.resolve_dimensions("9:16"), (512, 704))
        self.assertEqual(hf_ai_video.resolve_dimensions("16:9"), (704, 512))
        self.assertEqual(hf_ai_video.resolve_dimensions("1:1"), (512, 512))
        self.assertEqual(hf_ai_video.clamp_duration("10"), 5.0)
        self.assertEqual(hf_ai_video.clamp_duration("0.5"), 2.0)
        self.assertEqual(hf_ai_video.clamp_duration("invalid", default=4.0), 4.0)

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


if __name__ == "__main__":
    unittest.main()
