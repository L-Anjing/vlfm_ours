"""Tests for the shared compact 3-panel + HUD + legend diagnostic MP4 convention."""
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from scripts.eval.diagnostic_video_renderer import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    HUD_H,
    LEGEND_ITEMS,
    PANEL_H,
    PANEL_W,
    VIDEO_CONVENTION,
    _draw_legend_row,
    _legend_layout,
)
from scripts.eval.post_eval_method import verify_diagnostic_video_convention


class TestDiagnosticVideoConvention(unittest.TestCase):
    def test_layout_dimensions_and_legend_visibility(self) -> None:
        assert VIDEO_CONVENTION == "compact-3panel-hud-legend-v2"
        assert (PANEL_W, PANEL_H, HUD_H) == (576, 432, 144)
        assert (FRAME_WIDTH, FRAME_HEIGHT) == (1728, 576)
        fs, placements = _legend_layout(FRAME_WIDTH, 124, HUD_H)
        self.assertGreaterEqual(fs, 0.34)
        self.assertEqual(len(placements), len(LEGEND_ITEMS))
        for kind, text, x, y in placements:
            tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0]
            self.assertGreaterEqual(x, 8)
            self.assertLessEqual(x + 22 + tw, FRAME_WIDTH - 8)
            self.assertGreaterEqual(y - 10, 0)
            self.assertLessEqual(y + 6, HUD_H)
        bar = np.full((HUD_H, FRAME_WIDTH, 3), (20, 20, 24), dtype=np.uint8)
        _draw_legend_row(bar, 124)
        # Legend strip must contain drawn bright pixels across both horizontal halves.
        strip = bar[95:, :, :]
        self.assertGreater(int((strip.max(axis=2) > 100).sum()), 500)
        self.assertGreater(int((strip[:, :FRAME_WIDTH // 2].max(axis=2) > 100).sum()), 100)
        self.assertGreater(int((strip[:, FRAME_WIDTH // 2:].max(axis=2) > 100).sum()), 100)

    def test_convention_verifier_rejects_old_height_and_accepts_new(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "old.mp4"
            w = cv2.VideoWriter(str(old), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1728, 536))
            for _ in range(3):
                w.write(np.full((536, 1728, 3), 80, dtype=np.uint8))
            w.release()
            ok, meta = verify_diagnostic_video_convention(old)
            self.assertFalse(ok)
            self.assertFalse(meta["conforms"])

            new = Path(tmp) / "new.mp4"
            w = cv2.VideoWriter(str(new), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (FRAME_WIDTH, FRAME_HEIGHT))
            for _ in range(3):
                w.write(np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 80, dtype=np.uint8))
            w.release()
            ok, meta = verify_diagnostic_video_convention(new)
            self.assertTrue(ok)
            self.assertTrue(meta["conforms"])
            self.assertEqual(meta["convention"], VIDEO_CONVENTION)
