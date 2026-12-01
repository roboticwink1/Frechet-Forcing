"""Paper-protocol metrics: CLIP-FD bins, flicker, reversal replay, counterfactual turns."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from miniworld.data.droid import pingpong_index, replay_indices
from miniworld.eval.paper import (
    PAPER_LATENT_BINS,
    block_change,
    commanded,
    count_reversals,
    flicker_stats,
    frame_of_latent,
    rgb_len,
    score_turns,
    select_reversible_episodes,
    summarise_aligned,
    summarise_droid,
    task_is_reversible,
    turn_poses,
)


def _ramp(steps, seam, inside, size=32) -> torch.Tensor:
    frames = [torch.full((3, size, size), 0.1)]
    for src in range(steps):
        jump = seam if src % 8 == 4 else inside
        frames.append(frames[-1] + jump)
    return torch.stack(frames)


def _change(seam: float, inside: float, steps: int = 299) -> torch.Tensor:
    frame = torch.arange(steps)
    change = torch.full((steps,), inside)
    change[frame % 8 == 4] = seam
    return change


class PaperMetricTest(unittest.TestCase):
    def test_published_bin_edges_are_latent_aligned(self) -> None:
        edges = [frame_of_latent(j) for j in PAPER_LATENT_BINS]
        self.assertEqual(edges, [1, 253, 509, 1021, 1789, 2997, 4001])
        self.assertEqual(frame_of_latent(224), 893)
        self.assertEqual(frame_of_latent(896), 3581)
        self.assertEqual(rgb_len(1024), 4093)
        self.assertEqual(rgb_len(1001), 4001)
        self.assertEqual(rgb_len(448), 1789)

    def test_chunk_redraw_is_four_times_the_interior(self) -> None:
        smooth = block_change(_ramp(40, seam=0.01, inside=0.01))
        redraw = block_change(_ramp(40, seam=0.04, inside=0.01))
        self.assertAlmostEqual(flicker_stats([smooth], 0, 40)["flick_chunk"], 1.0, places=4)
        self.assertAlmostEqual(flicker_stats([redraw], 0, 40)["flick_chunk"], 4.0, places=3)
        mixed = flicker_stats([_change(0.20, 0.05), _change(0.05, 0.05)], 1, 253)
        self.assertAlmostEqual(mixed["flick_chunk"], 2.0, places=4)

    def test_eleven_reversals_on_a_360_frame_episode(self) -> None:
        self.assertEqual(count_reversals(pingpong_index(5, 20)), 4)
        self.assertEqual(count_reversals(pingpong_index(360, rgb_len(1024))), 11)
        self.assertEqual(count_reversals(pingpong_index(5, 5)), 0)

    def test_backward_command_uses_the_four_frame_lag(self) -> None:
        index, ahead, rows = replay_indices(10, 15, lead=4, command_lead=4)
        self.assertEqual(int(rows[0]), 0)
        backward = np.where(np.diff(index) < 0)[0]
        self.assertGreater(len(backward), 0)
        step = int(backward[0])
        self.assertEqual(int(rows[step]), int(ahead[step]) - 4)

    def test_commanded_fork_is_70_5_degrees(self) -> None:
        poses = torch.zeros(1200, 16)
        poses[:, 0] = poses[:, 1] = 0.7
        poses[:, 2] = poses[:, 3] = 0.5
        poses[:, 4] = poses[:, 8] = poses[:, 12] = 1.0
        prefix, turn_len, deg = 224, 12, 0.75
        start = frame_of_latent(prefix)
        span = rgb_len(prefix + turn_len) - 1 - start
        left = turn_poses(poses, start + 1, 4 * turn_len, deg)
        right = turn_poses(poses, start + 1, 4 * turn_len, -deg)
        yaw_l = commanded(left, [start], span)[0][0]
        yaw_r = commanded(right, [start], span)[0][0]
        self.assertAlmostEqual(yaw_l - yaw_r, 70.5, places=5)

    def test_turn_accuracy_matches_the_paired_sign(self) -> None:
        rows = []
        for i in range(32):
            if i == 0:
                turns = {(896, "L"): (-10.0, 35.25), (896, "R"): (10.0, -35.25)}
            else:
                turns = {(896, "L"): (21.0, 35.25), (896, "R"): (-14.25, -35.25)}
            rows.append({"turns": turns})
        scored = score_turns(rows, 896)
        self.assertAlmostEqual(scored["turn_acc"], 31 / 32)
        self.assertAlmostEqual(scored["turn_acc_pct"], 100 * 31 / 32)
        self.assertAlmostEqual(scored["turn_cmd_deg"], 70.5, places=5)
        self.assertAlmostEqual(scored["branch_acc"], 31 / 32)

    def test_droid_summary_reports_psnr_luma_flicker_and_clip_floor(self) -> None:
        length = 300
        features = torch.randn(40, 3, generator=torch.Generator().manual_seed(0))
        i3d = torch.randn(20, 4)
        row = {
            "psnr": torch.full((length,), 21.5),
            "luma": torch.full((length,), 0.50),
            "luma_gt": torch.full((length,), 0.25),
            "lap": torch.full((length,), 2.0),
            "lap_gt": torch.full((length,), 1.0),
            "block": _change(0.20, 0.05, length - 1),
            "block_gt": _change(0.05, 0.05, length - 1),
            "clip_pred": features.clone(),
            "clip_gt": features.clone(),
            "clip_ref": features.clone(),
            "i3d": i3d.clone(),
            "i3d_gt": i3d.clone(),
            "n_reversals": 11,
        }
        summary = summarise_droid([row, row], [1, 64, 128], stride=8)
        first = summary["L0001-0064"]
        self.assertEqual(first["frames"], "1-253")
        self.assertAlmostEqual(first["psnr"], 21.5)
        self.assertAlmostEqual(first["luma"], 2.0)
        self.assertAlmostEqual(first["sharp"], 2.0)
        self.assertAlmostEqual(first["flick_chunk"], 4.0, places=4)
        self.assertAlmostEqual(first["real_flick_chunk"], 1.0, places=4)
        self.assertAlmostEqual(first["clip_fd"], first["real_clip_fd"])
        self.assertEqual(summary["meta"]["reversals_median"], 11)

    def test_aligned_summary_skips_bins_past_the_clip(self) -> None:
        frames = _ramp(80, seam=0.02, inside=0.02)
        gt = frames.clone()
        from miniworld.eval.paper import aligned_row

        row = aligned_row(frames, gt)
        summary = summarise_aligned([row], [1, 64, 128])
        self.assertIn("L0001-0064", summary)
        self.assertNotIn("L0064-0128", summary)
        self.assertAlmostEqual(summary["L0001-0064"]["luma"], 1.0, places=4)
        self.assertAlmostEqual(summary["L0001-0064"]["flick_chunk"], 1.0, places=3)

    def test_reversible_episode_filter(self) -> None:
        self.assertTrue(task_is_reversible("pick up the cup and place it on the plate"))
        self.assertFalse(task_is_reversible("pour water into the cup"))
        self.assertFalse(task_is_reversible("walk across the room"))
        with tempfile.TemporaryDirectory() as tmp:
            meta = Path(tmp) / "meta"
            meta.mkdir()
            records = [
                {"episode_index": 10, "length": 360, "tasks": ["pick up the cup and place it"]},
                {"episode_index": 11, "length": 360, "tasks": ["pour water into the cup"]},
                {"episode_index": 12, "length": 80, "tasks": ["move the cup"]},
                {"episode_index": 13, "length": 400, "tasks": ["look around the kitchen"]},
            ]
            (meta / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
            chosen = select_reversible_episodes(tmp, episode_from=0, clips=8)
        self.assertEqual([item["episode"] for item in chosen], [10])


if __name__ == "__main__":
    unittest.main()
