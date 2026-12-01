"""Unit tests for the public MiniWorld package API."""

from __future__ import annotations

import argparse
import unittest

import torch

from miniworld.conditioning.actions import build_cond_seq_from_actions
from miniworld.conditioning.poses import compute_ray_encoding, downsample_poses_to_latent
from miniworld.data.resize import short_side_hw
from miniworld.denoiser import DenoiserConfig
from miniworld.miniworld import MiniWorldModel, MiniWorldModels
from miniworld.sample import resolve_latent_frames


class PublicApiTest(unittest.TestCase):
    """Exercise lightweight public APIs without datasets or checkpoints."""

    def test_public_model_names(self) -> None:
        self.assertEqual(set(MiniWorldModels), {"B", "L", "0.5B", "1B", "3B"})

    def test_action_conditioning_shape(self) -> None:
        actions = torch.randn(2, 8, 7)
        cond = build_cond_seq_from_actions(actions)
        self.assertEqual(tuple(cond.shape), (2, 3, 28))
        self.assertTrue(torch.allclose(cond[:, 0], torch.zeros_like(cond[:, 0])))
        self.assertTrue(torch.allclose(cond[:, 1:], actions.reshape(2, 2, 28)))

    def test_action_conditioning_rejects_non_chunk_aligned_length(self) -> None:
        with self.assertRaises(ValueError):
            build_cond_seq_from_actions(torch.randn(1, 9, 7))

    def test_pose_conditioning_shapes(self) -> None:
        raw_pose = torch.zeros(1, 9, 16)
        raw_pose[..., 0] = 1.0
        raw_pose[..., 1] = 1.0
        raw_pose[..., 2] = 0.5
        raw_pose[..., 3] = 0.5
        raw_pose[..., 4] = 1.0
        raw_pose[..., 8] = 1.0
        raw_pose[..., 12] = 1.0

        latent_all = downsample_poses_to_latent(raw_pose, 3)
        self.assertEqual(tuple(latent_all.shape), (1, 3, 4, 16))
        enc = compute_ray_encoding(latent_all, h_lat=2, w_lat=3, freq=2)
        self.assertEqual(tuple(enc.shape), (1, 3, 96, 2, 3))

    def test_denoiser_defaults_are_public(self) -> None:
        cfg = DenoiserConfig()
        self.assertEqual(cfg.wm_model, "1B")
        self.assertEqual(cfg.df_chunk_size, 2)
        self.assertGreater(cfg.df_ardiff_step, 0)

    def test_tiny_model_instantiates(self) -> None:
        model = MiniWorldModel(
            input_size=(2, 2),
            in_channels=4,
            num_frames=2,
            patch_size=1,
            hidden_size=32,
            depth=1,
            num_heads=4,
            cond_dim=8,
            use_checkpoint=False,
        )
        self.assertGreater(sum(p.numel() for p in model.parameters()), 0)

    def test_short_side_game_walking_480(self) -> None:
        self.assertEqual(short_side_hw(1080, 1920, 480), (480, 848))
        height, width = short_side_hw(1080, 1920, 480)
        self.assertEqual(height % 16, 0)
        self.assertEqual(width % 16, 0)

    def test_forward_accepts_window_shorter_than_rope(self) -> None:
        model = MiniWorldModel(
            input_size=(2, 3),
            in_channels=4,
            num_frames=2,
            rope_num_frames=4,
            patch_size=1,
            hidden_size=32,
            depth=1,
            num_heads=4,
            cond_dim=8,
            use_checkpoint=False,
        )
        self.assertEqual(int(model.feat_rope._num_frames), 4)
        video = model.unpatchify(torch.randn(1, 2 * 2 * 3, 4))
        self.assertEqual(tuple(video.shape), (1, 4, 2, 2, 3))
        cos, _ = model.feat_rope._get_freqs(2, torch.device("cpu"), start_frame=0)
        self.assertEqual(int(cos.shape[0]), 2 * 2 * 3)

    def test_resolve_latent_frames_prefers_rope_extent(self) -> None:
        args = argparse.Namespace(resize_h=480, resize_w=848, spatial_downsample=16)
        frames = resolve_latent_frames({}, {"latent_frames": 16, "trained_num_frames": 64}, args)
        self.assertEqual(frames, 64)


if __name__ == "__main__":
    unittest.main()
