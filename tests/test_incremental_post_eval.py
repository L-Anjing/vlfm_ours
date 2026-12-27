"""Regression tests for incremental per-method post-evaluation & Best/Worst video generation."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.eval.post_eval_method import run_post_eval, verify_video_integrity


def _mock_video_renderer(run_dir: Path, ep_row: dict, fixture_path: Path, out_mp4: Path, tag: str) -> bool:
    """Fast deterministic synthetic MP4 writer for unit-testing pipeline without Habitat GPU."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, 10.0, (160, 120))
    for i in range(12):
        frame = np.full((120, 160, 3), (i * 20) % 255, dtype=np.uint8)
        cv2.putText(frame, f"{tag} ep{ep_row['ep_idx']}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        writer.write(frame)
    writer.release()
    return True


class TestIncrementalPostEval(unittest.TestCase):
    def test_method1_evaluates_and_renders_videos_while_method2_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m1_dir = root / "method_a"
            m2_dir = root / "method_b_incomplete"
            (m1_dir / "episodes" / "ep_000").mkdir(parents=True)
            (m1_dir / "episodes" / "ep_001").mkdir(parents=True)
            m2_dir.mkdir(parents=True)  # Subsequent method still incomplete / empty!

            # Write minimal steps.jsonl for ep 0 (best) and ep 1 (worst)
            for ep_idx in (0, 1):
                steps = [
                    {"step": t, "pose_xy": [0.25 * t, 0.0], "action": 1, "mode": "explore", "nbv_decision": {"decision": "global_frontier"}}
                    for t in range(5)
                ]
                (m1_dir / "episodes" / f"ep_{ep_idx:03d}" / "steps.jsonl").write_text(
                    "\n".join(json.dumps(s) for s in steps) + "\n"
                )

            # Ep 0 discovers both GT instances early; Ep 1 discovers 0 GT instances
            summaries = [
                {
                    "ep_idx": 0, "target_category": "chair", "steps": 500, "path_length": 20.0,
                    "registered_instances": [
                        {"instance_id": 0, "centroid_3d": [1.0, 0.0, 0.5], "discovery_step": 10},
                        {"instance_id": 1, "centroid_3d": [3.0, 0.0, 0.5], "discovery_step": 20},
                    ],
                },
                {
                    "ep_idx": 1, "target_category": "bed", "steps": 500, "path_length": 15.0,
                    "registered_instances": [],
                },
            ]
            (m1_dir / "episodes_summary.jsonl").write_text("\n".join(json.dumps(s) for s in summaries) + "\n")

            gt_by_ep = {
                0: [
                    {"object_id": 1, "center_episodic": [1.0, 0.0, 0.5], "aabb_sizes_3d": [0.5, 0.5, 0.5]},
                    {"object_id": 2, "center_episodic": [3.0, 0.0, 0.5], "aabb_sizes_3d": [0.5, 0.5, 0.5]},
                ],
                1: [
                    {"object_id": 3, "center_episodic": [5.0, 0.0, 0.5], "aabb_sizes_3d": [1.0, 1.0, 1.0]},
                    {"object_id": 4, "center_episodic": [8.0, 0.0, 0.5], "aabb_sizes_3d": [1.0, 1.0, 1.0]},
                ],
            }

            # 1. Run post-eval on Method 1 while Method 2 is incomplete
            res1 = run_post_eval(m1_dir, gt_by_ep_override=gt_by_ep, render_videos=True, video_renderer=_mock_video_renderer)
            self.assertEqual(res1["best_episode"]["ep_idx"], 0)
            self.assertEqual(res1["worst_episode"]["ep_idx"], 1)
            best_p = Path(res1["videos"]["BEST"]["path"])
            worst_p = Path(res1["videos"]["WORST"]["path"])
            self.assertEqual(res1["videos"]["BEST"]["status"], "generated_valid")
            self.assertEqual(res1["videos"]["WORST"]["status"], "generated_valid")
            self.assertTrue(verify_video_integrity(best_p)[0])
            self.assertTrue(verify_video_integrity(worst_p)[0])
            self.assertTrue((m1_dir / "summary.json").exists())
            self.assertTrue((m1_dir / "episodes.csv").exists())
            self.assertTrue((m1_dir / "recall_curves.csv").exists())

            # 2. Duplicate prevention on re-run
            res2 = run_post_eval(m1_dir, gt_by_ep_override=gt_by_ep, render_videos=True, video_renderer=_mock_video_renderer)
            self.assertEqual(res2["videos"]["BEST"]["status"], "reused_valid")
            self.assertEqual(res2["videos"]["WORST"]["status"], "reused_valid")

            # 3. Missing-video regeneration
            worst_p.unlink()
            res3 = run_post_eval(m1_dir, gt_by_ep_override=gt_by_ep, render_videos=True, video_renderer=_mock_video_renderer)
            self.assertEqual(res3["videos"]["BEST"]["status"], "reused_valid")
            self.assertEqual(res3["videos"]["WORST"]["status"], "generated_valid")
            self.assertTrue(verify_video_integrity(worst_p)[0])


if __name__ == "__main__":
    unittest.main()
