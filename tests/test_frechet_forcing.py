"""Unit tests for Fréchet Forcing objectives (L_anc, L_ctx, L_real)."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import torch

from miniworld.denoiser import DenoiserConfig, DiffusionForcingDenoiser
from miniworld.miniworld import MiniWorldModel, MiniWorldModels
from miniworld.posttrain.fd_loss import MomentEMA, frechet_distance, gather_features, psd_sqrt
from miniworld.posttrain.latent_fd import (
    SPACE,
    fit_reference,
    latent_features,
    latent_fd_loss,
    load_latent_judge,
    pool_latents,
)
from miniworld.posttrain.selfroll import (
    SelfRollConfig,
    _window_timesteps,
    anchor_grid,
    anchored_history,
    context_drift,
    selfroll_loss,
)
from miniworld.posttrain.staircase_rollout import staircase_rollout
from miniworld.posttrain.train_selfroll import fd_ramp_weight

CHUNK = 2
TOTAL = 12
COND_DIM = 8


def _tiny_student() -> DiffusionForcingDenoiser:
    MiniWorldModels["_tiny_selfroll_test"] = lambda **kw: MiniWorldModel(
        depth=2, hidden_size=32, num_heads=4, patch_size=1, **kw
    )
    try:
        cfg = DenoiserConfig(
            wm_model="_tiny_selfroll_test",
            latent_size=(2, 3),
            latent_channels=4,
            latent_frames=TOTAL,
            trained_num_frames=TOTAL,
            cond_dim=COND_DIM,
            df_chunk_size=CHUNK,
            df_ardiff_step=1,
            num_sampling_steps=3,
            cfg_scale=1.0,
            cond_dropout_prob=0.0,
            timestep_shift=2.0,
        )
        return DiffusionForcingDenoiser(cfg)
    finally:
        MiniWorldModels.pop("_tiny_selfroll_test", None)


def _cfg(**kw) -> SelfRollConfig:
    base = dict(
        self_chunks=3,
        sup_chunks=2,
        history_len=1,
        num_steps=3,
        ar_step=1,
        inflight_chunks=3,
        max_cache_chunks=3,
        sink_frames=1,
    )
    base.update(kw)
    return SelfRollConfig(**base)


def scipy_fid(mu1, sigma1, mu2, sigma2) -> float:
    from scipy import linalg

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def random_gaussian(dim: int, n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(dim, dim, generator=g)
    return torch.randn(n, dim, generator=g) @ a + torch.randn(dim, generator=g)


def moving_clips(
    n: int, t: int = 24, c: int = 6, h: int = 8, w: int = 10, growth: float = 0.02
) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    base = torch.randn(n, c, 1, h, w, generator=g)
    out = [torch.roll(base, shifts=step, dims=-1) * (1.0 + growth * step) for step in range(t)]
    return torch.cat(out, dim=2)


class FrechetNumericsTest(unittest.TestCase):
    def test_matches_scipy_matrix_square_root(self) -> None:
        dim = 24
        x, y = random_gaussian(dim, 400, 0), random_gaussian(dim, 400, 1)
        mu, sigma = x.mean(0).double(), torch.from_numpy(np.cov(x.numpy(), rowvar=False))
        mu_r, sigma_r = y.mean(0).double(), torch.from_numpy(np.cov(y.numpy(), rowvar=False))

        ours = float(frechet_distance(mu, sigma, mu_r, sigma_r, psd_sqrt(sigma_r)))
        theirs = scipy_fid(mu.numpy(), sigma.numpy(), mu_r.numpy(), sigma_r.numpy())
        self.assertAlmostEqual(ours, theirs, delta=abs(theirs) * 1e-6 + 1e-6)

    def test_identical_distributions_score_zero(self) -> None:
        dim = 16
        x = random_gaussian(dim, 300, 2)
        mu, sigma = x.mean(0).double(), torch.from_numpy(np.cov(x.numpy(), rowvar=False))
        fd = float(frechet_distance(mu, sigma, mu, sigma, psd_sqrt(sigma)))
        self.assertAlmostEqual(fd, 0.0, delta=1e-6)

    def test_ema_gradients_reach_batch_only(self) -> None:
        dim = 8
        ema = MomentEMA(dim=dim, beta=0.999)
        ema.warm_start(random_gaussian(dim, 1000, 6))
        ref = random_gaussian(dim, 1000, 7)
        mu_r = ref.mean(0).double()
        sigma_r = torch.from_numpy(np.cov(ref.numpy(), rowvar=False))

        batch = random_gaussian(dim, 16, 8).requires_grad_(True)
        mu, sigma = ema.stats(batch)
        frechet_distance(mu, sigma, mu_r, sigma_r, psd_sqrt(sigma_r)).backward()
        self.assertIsNotNone(batch.grad)
        self.assertGreater(batch.grad.abs().sum().item(), 0.0)
        self.assertIs(gather_features(batch), batch)


class LatentFDTest(unittest.TestCase):
    def test_pooling_and_window_features(self) -> None:
        z = torch.randn(2, 6, 5, 8, 10)
        pooled = pool_latents(z)
        self.assertEqual(pooled.shape, (2, 5, 12))
        torch.testing.assert_close(pooled[0, 3, :6], z[0, :, 3].mean(dim=(-2, -1)))
        torch.testing.assert_close(
            pooled[0, 3, 6:], z[0, :, 3].var(dim=(-2, -1), unbiased=False).sqrt()
        )

        clips = moving_clips(1)
        feats = latent_features(clips, window=3, stride=1, drop_first=2)
        p = pool_latents(clips)[:, 2:]
        self.assertEqual(feats.shape, (p.shape[1] - 2, 3 * p.shape[-1]))
        torch.testing.assert_close(feats[4], torch.cat([p[0, 4], p[0, 5], p[0, 6]]))

    def test_latent_judge_gradient_and_centred_mode(self) -> None:
        stats = fit_reference(moving_clips(24), window=2, stride=1, drop_first=2, centred=True)
        path = os.path.join(tempfile.mkdtemp(), "ref.npz")
        np.savez(path, **stats)
        judge = load_latent_judge(path, torch.device("cpu"))
        self.assertTrue(judge.centred)
        clips = moving_clips(4)
        judge.ema.warm_start(judge.features(clips, centre_on=clips))
        latents = moving_clips(2).clone().requires_grad_(True)
        loss, logs = latent_fd_loss([judge], latents, centre_on=latents.detach())
        loss.backward()
        self.assertIn(f"fd_{SPACE}", logs)
        self.assertIsNotNone(latents.grad)
        self.assertGreater(float(latents.grad.abs().sum()), 0.0)


class SelfRollLossTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.student = _tiny_student()
        self.latents = torch.randn(1, 4, TOTAL, 2, 3)
        self.cond = torch.randn(1, TOTAL, COND_DIM)

    def test_gt_and_self_history_modes(self) -> None:
        loss, stats = selfroll_loss(self.student, self.latents, self.cond, _cfg(history_mode="gt"))
        self.assertEqual(stats["ctx_gap"], 0.0)
        self.assertTrue(torch.isfinite(loss))

        for mode in ("free", "anchored"):
            _, s = selfroll_loss(self.student, self.latents, self.cond, _cfg(history_mode=mode))
            self.assertGreater(s["ctx_gap"], 1e-3, mode)

    def test_ladder_grid_and_anchoring(self) -> None:
        got = anchor_grid(self.student, _cfg(anchor_grid="ladder", anchor_t=0.78, num_steps=3))
        self.assertEqual([round(x, 4) for x in got], [0.8, 0.5, 0.0])
        self.assertEqual(got[-1], 0.0)
        with self.assertRaises(ValueError):
            anchor_grid(self.student, _cfg(anchor_grid="ladder", anchor_t=0.05, num_steps=3))

        gaps = {}
        for anchor_t in (0.5, 1.0):
            torch.manual_seed(7)
            hist, _ = anchored_history(
                self.student,
                self.latents,
                self.cond,
                6,
                _cfg(history_mode="anchored", anchor_t=anchor_t, num_steps=3),
            )
            gaps[anchor_t] = float((hist - self.latents[:, :, :6]).norm())
        self.assertLess(gaps[0.5], gaps[1.0])

        with self.assertRaises(ValueError):
            staircase_rollout(
                self.student, self.latents, self.cond, total_len=6, anchor_latents=self.latents
            )

    def test_gradient_and_window_timesteps(self) -> None:
        loss, _ = selfroll_loss(self.student, self.latents, self.cond, _cfg(history_mode="anchored"))
        loss.backward()
        grads = [p.grad for p in self.student.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(any(g.abs().sum() > 0 for g in grads))

        t = _window_timesteps(self.student, 2, 6, torch.device("cpu"), torch.float32)
        self.assertEqual(t.shape, (2, 6))
        per_chunk = t.view(2, 3, CHUNK)
        deltas = per_chunk[:, 1:, 0] - per_chunk[:, :-1, 0]
        self.assertTrue(bool((deltas >= -1e-6).all()))

    def test_fd_ramp_weight_and_context_drift(self) -> None:
        self.assertEqual(fd_ramp_weight(0, 0.5, warmup=8, ramp=200), 0.0)
        self.assertAlmostEqual(fd_ramp_weight(8, 1.0, warmup=8, ramp=100), 0.01)
        self.assertAlmostEqual(fd_ramp_weight(207, 0.5, warmup=8, ramp=200), 0.5)

        gt = torch.randn(1, 4, 6, 2, 3)
        ctx = gt.clone()
        ctx[:, :, -CHUNK:] += 3.0
        stats = context_drift(ctx, gt, CHUNK)
        self.assertGreater(stats["ctx_gap_tail"], stats["ctx_gap"])


if __name__ == "__main__":
    unittest.main()
