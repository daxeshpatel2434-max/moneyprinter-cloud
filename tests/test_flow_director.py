"""Unit tests for FlowStudio exact scene resolution, word-for-word lock, and ASS subtitles."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import flow_director  # noqa: E402


class TestFlowDirector(unittest.TestCase):
    def test_split_text_to_scenes_preserves_exact_words(self) -> None:
        script = "Scene one exact words.\n---\nScene two exact words!"
        parts = flow_director.split_text_to_scenes(script)
        self.assertEqual(parts, ["Scene one exact words.", "Scene two exact words!"])

        para = "First sentence stays exact. Second sentence stays exact!"
        parts2 = flow_director.split_text_to_scenes(para)
        self.assertEqual(parts2, ["First sentence stays exact.", "Second sentence stays exact!"])

    def test_resolve_storyboard_word_for_word_lock(self) -> None:
        exact_line_1 = "Welcome to Mars colony alpha."
        exact_line_2 = "Every second of oxygen counts here."
        scenes = flow_director.resolve_storyboard(
            topic="Ignored when storyboard supplied",
            language="en",
            extra_opts={
                "script_locked": True,
                "voiceover_enabled": True,
                "storyboard": [
                    {
                        "narration": exact_line_1,
                        "visual_prompt": "Wide shot of red Mars domes at sunrise",
                        "duration_mode": "strict",
                        "duration_sec": 4.5,
                        "camera_motion": "zoom_in",
                        "visual_source": "ai_keyframe_i2v",
                    },
                    {
                        "narration": exact_line_2,
                        "visual_prompt": "Astronaut checking glowing oxygen gauge inside airlock",
                        "duration_mode": "auto_voice",
                        "camera_motion": "pan_right",
                        "visual_source": "ai_keyframe_motion",
                    },
                ],
            },
            gemini_api_key="",
        )
        self.assertEqual(len(scenes), 2)
        self.assertEqual(scenes[0].narration, exact_line_1)
        self.assertEqual(scenes[0].duration_mode, "strict")
        self.assertEqual(scenes[0].duration_sec, 4.5)
        self.assertEqual(scenes[1].narration, exact_line_2)
        self.assertEqual(scenes[1].visual_source, "ai_keyframe_motion")

    def test_silent_storyboard_forces_strict_duration(self) -> None:
        scenes = flow_director.resolve_storyboard(
            topic="A cybernetic owl flying over neon Tokyo rain",
            language="en",
            extra_opts={
                "voiceover_enabled": False,
                "script_locked": True,
                "default_scene_duration": 5.0,
            },
            gemini_api_key="",
        )
        self.assertEqual(len(scenes), 1)
        self.assertEqual(scenes[0].narration, "")
        self.assertEqual(scenes[0].duration_mode, "strict")
        self.assertEqual(scenes[0].duration_sec, 5.0)
        self.assertIn("cybernetic owl", scenes[0].visual_prompt.lower())

    def test_word_timing_distribution_and_ass_generation(self) -> None:
        words = flow_director.distribute_word_timings("Exact timing test now", 3.0)
        self.assertEqual([w.text for w in words], ["Exact", "timing", "test", "now"])
        self.assertGreater(words[0].start, 0.0)
        self.assertLessEqual(words[-1].end, 3.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            ps1 = flow_director.PreparedScene(
                spec=flow_director.SceneSpec(index=1, narration="Exact timing test now"),
                audio_path=Path(tmpdir) / "a1.wav",
                audio_duration=2.8,
                scene_duration=3.0,
                word_timings=words,
            )
            ass = flow_director.build_ass_subtitles(
                [ps1],
                width=1080,
                height=1920,
                language="en",
                style="karaoke_highlight",
                position="two_thirds_bottom",
                font_size=68,
                text_color="#FFFFFF",
                accent_color="#22D3EE",
                stroke_color="#000000",
                stroke_width=2.5,
                bg_enabled=False,
                bg_color="#000000",
            )
        self.assertIn("PlayResX: 1080", ass)
        self.assertIn("Dialogue: 0,", ass)
        self.assertIn("Exact", ass)
        self.assertIn("now", ass)

    def test_hex_to_ass_bgr_and_rate_format(self) -> None:
        self.assertEqual(flow_director.hex_to_ass_bgr("#22D3EE"), "&H00EED322")
        self.assertEqual(flow_director.format_edge_rate(1.05), "+5%")
        self.assertEqual(flow_director.format_edge_rate(0.90), "-10%")
        self.assertEqual(flow_director.resolve_voice("hi", "en-AU-NatashaNeural-Female"), "hi-IN-MadhurNeural")
        self.assertEqual(flow_director.resolve_voice("en", "en-AU-NatashaNeural-Female"), "en-AU-NatashaNeural")

    def test_flow_style_anchor_and_continuity_flag(self) -> None:
        scenes = flow_director.resolve_storyboard(
            topic="Mars",
            language="en",
            extra_opts={
                "style_anchor": "35mm Kodak film, astronaut in white suit",
                "storyboard": [
                    {
                        "narration": "Step one.",
                        "visual_prompt": "Walking on red sand",
                        "camera_motion": "tracking",
                        "continue_from_prev": False,
                    },
                    {
                        "narration": "Step two.",
                        "visual_prompt": "Reaching obsidian gate",
                        "camera_motion": "aerial",
                        "continue_from_prev": True,
                    },
                ],
            },
            gemini_api_key="",
        )
        self.assertIn("35mm Kodak film", scenes[0].visual_prompt)
        self.assertIn("Steadicam tracking shot", scenes[0].visual_prompt)
        self.assertFalse(scenes[0].continue_from_prev)
        self.assertTrue(scenes[1].continue_from_prev)
        self.assertIn("aerial drone shot", scenes[1].visual_prompt)

    def test_default_ugc_asset_applies_to_scenes(self) -> None:
        scenes = flow_director.resolve_storyboard(
            topic="Smile and wave at camera",
            language="en",
            extra_opts={
                "voiceover_enabled": False,
                "default_ugc_asset": "creator.jpg",
                "default_scene_duration": 5.0,
            },
            gemini_api_key="",
        )
        self.assertEqual(len(scenes), 1)
        self.assertEqual(scenes[0].ugc_asset, "creator.jpg")
        self.assertEqual(scenes[0].visual_source, "ugc_asset")
        self.assertIn("Smile and wave at camera", scenes[0].visual_prompt)


if __name__ == "__main__":
    unittest.main()
