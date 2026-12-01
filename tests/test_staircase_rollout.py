"""Parity and gradient-wiring tests for the AR-diffusion staircase rollout."""

from __future__ import annotations

import unittest
from typing import List, Optional

import torch

from miniworld.denoiser import DenoiserConfig, DiffusionForcingDenoiser
from miniworld.miniworld import MiniWorldModel, MiniWorldModels
from miniworld.posttrain.staircase_rollout import effective_ladder_steps, staircase_rollout


def _tiny_factory(**kwargs):
    return MiniWorldModel(depth=2, hidden_size=32, num_heads=4, patch_size=1, **kwargs)


CHUNK = 2
INFLIGHT = 3
MAX_CACHE = 2
STEPS = 3
TOTAL_LEN = 12
COND_DIM = 8


def _build_tiny_denoiser(
    use_checkpoint: bool = False, cond_dropout_prob: float = 0.0
) -> DiffusionForcingDenoiser:
    MiniWorldModels["_tiny_staircase_test"] = _tiny_factory
    try:
        cfg = DenoiserConfig(
            wm_model="_tiny_staircase_test",
            latent_size=(2, 3),
            latent_channels=4,
            latent_frames=TOTAL_LEN,
            trained_num_frames=TOTAL_LEN,
            cond_dim=COND_DIM,
            df_chunk_size=CHUNK,
            df_ardiff_step=1,
            num_sampling_steps=STEPS,
            cfg_scale=1.0,
            cond_dropout_prob=cond_dropout_prob,
            wm_use_checkpoint=bool(use_checkpoint),
            timestep_shift=2.0,
        )
        denoiser = DiffusionForcingDenoiser(cfg)
    finally:
        MiniWorldModels.pop("_tiny_staircase_test", None)
    return denoiser.eval()


def _fixture(use_checkpoint: bool = False, cond_dropout_prob: float = 0.0):
    torch.manual_seed(0)
    denoiser = _build_tiny_denoiser(use_checkpoint, cond_dropout_prob)
    latents = torch.randn(1, 4, TOTAL_LEN, 2, 3)
    cond = torch.randn(1, TOTAL_LEN, COND_DIM)
    noise = torch.randn(1, 4, TOTAL_LEN, 2, 3)
    return denoiser, latents, cond, noise


class LadderClampTest(unittest.TestCase):
    def test_residence_cap_clamps_steps(self) -> None:
        self.assertEqual(effective_ladder_steps(16, total_chunks=48, inflight_chunks=8, ar_step=1), 8)
        self.assertEqual(effective_ladder_steps(8, total_chunks=48, inflight_chunks=8, ar_step=1), 8)
        self.assertEqual(effective_ladder_steps(40, total_chunks=48, inflight_chunks=8, ar_step=5), 40)

    def test_short_sequence_keeps_full_ladder(self) -> None:
        self.assertEqual(effective_ladder_steps(16, total_chunks=4, inflight_chunks=8, ar_step=1), 16)


class StaircaseParityTest(unittest.TestCase):
    """Verify training rollout matches streaming inference exactly."""

    def test_matches_streaming_inference(self) -> None:
        denoiser, latents, cond, noise = _fixture()
        with torch.no_grad():
            ref = denoiser.generate_eval_latents_streaming(
                latents,
                cond,
                total_len=TOTAL_LEN,
                history_len=1,
                max_cache_chunks=MAX_CACHE,
                inflight_chunks=INFLIGHT,
                sink_frames=1,
                noise=noise,
            )
            got = staircase_rollout(
                denoiser,
                latents,
                cond,
                total_len=TOTAL_LEN,
                history_len=1,
                num_steps=STEPS,
                ar_step=1,
                inflight_chunks=INFLIGHT,
                max_cache_chunks=MAX_CACHE,
                sink_frames=1,
                grad_outer_steps=0,
                noise=noise,
            )
        self.assertEqual(tuple(got.latents.shape), tuple(ref.shape))
        torch.testing.assert_close(got.latents, ref, rtol=0, atol=0)

    def test_grad_enabled_values_match_no_grad(self) -> None:
        denoiser, latents, cond, noise = _fixture()
        kwargs = dict(
            total_len=TOTAL_LEN,
            history_len=1,
            num_steps=STEPS,
            ar_step=1,
            inflight_chunks=INFLIGHT,
            max_cache_chunks=MAX_CACHE,
            sink_frames=1,
            noise=noise,
        )
        with torch.no_grad():
            plain = staircase_rollout(denoiser, latents, cond, grad_outer_steps=0, **kwargs)
        graded = staircase_rollout(denoiser, latents, cond, grad_outer_steps=STEPS, **kwargs)
        torch.testing.assert_close(graded.latents.detach(), plain.latents, rtol=0, atol=0)

    def test_train_mode_does_not_drop_conditioning(self) -> None:
        denoiser, latents, cond, noise = _fixture(cond_dropout_prob=0.5)
        net = denoiser.net
        original = net._resolve_drop_mask
        seen: List[Optional[torch.Tensor]] = []

        def spy(b, device, cond_drop):
            mask = original(b, device, cond_drop)
            seen.append(mask)
            return mask

        net._resolve_drop_mask = spy
        try:
            denoiser.train()
            with torch.no_grad():
                staircase_rollout(
                    denoiser,
                    latents,
                    cond,
                    total_len=TOTAL_LEN,
                    history_len=1,
                    num_steps=STEPS,
                    ar_step=1,
                    inflight_chunks=INFLIGHT,
                    max_cache_chunks=MAX_CACHE,
                    sink_frames=1,
                    grad_outer_steps=0,
                    noise=noise,
                )
        finally:
            net._resolve_drop_mask = original

        self.assertGreater(len(seen), 0)
        dropped = [i for i, m in enumerate(seen) if m is not None and bool(m.any())]
        self.assertEqual(dropped, [])
        self.assertTrue(denoiser.training)
        self.assertEqual(net.cond_dropout_prob, 0.5)


class StaircaseGradientTest(unittest.TestCase):
    def test_graded_tail_is_contiguous_and_differentiable(self) -> None:
        denoiser, latents, cond, noise = _fixture()
        out = staircase_rollout(
            denoiser,
            latents,
            cond,
            total_len=TOTAL_LEN,
            history_len=1,
            num_steps=STEPS,
            ar_step=1,
            inflight_chunks=INFLIGHT,
            max_cache_chunks=MAX_CACHE,
            sink_frames=1,
            grad_outer_steps=STEPS,
            noise=noise,
        )
        self.assertTrue(out.graded_chunks)
        self.assertEqual(
            out.graded_chunks,
            list(range(out.graded_chunks[0], out.graded_chunks[-1] + 1)),
        )
        self.assertEqual(out.grad_slice.stop, TOTAL_LEN)

        tail = out.latents[:, :, out.grad_slice]
        self.assertTrue(tail.requires_grad)
        tail.sum().backward()
        grads = [p.grad for p in denoiser.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(any(g.abs().sum() > 0 for g in grads))

    def test_chain_length_increases_towards_the_tail(self) -> None:
        denoiser, latents, cond, noise = _fixture()
        out = staircase_rollout(
            denoiser,
            latents,
            cond,
            total_len=TOTAL_LEN,
            history_len=1,
            num_steps=STEPS,
            ar_step=1,
            inflight_chunks=INFLIGHT,
            max_cache_chunks=MAX_CACHE,
            sink_frames=1,
            grad_outer_steps=STEPS,
            noise=noise,
        )
        self.assertEqual(out.chain_len, sorted(out.chain_len))
        self.assertLessEqual(max(out.chain_len), STEPS)

    def test_checkpointing_preserves_values_and_gradients(self) -> None:
        kwargs = dict(
            total_len=TOTAL_LEN,
            history_len=1,
            num_steps=STEPS,
            ar_step=1,
            inflight_chunks=INFLIGHT,
            max_cache_chunks=MAX_CACHE,
            sink_frames=1,
            grad_outer_steps=STEPS,
        )
        results = {}
        for use_ckpt in (False, True):
            denoiser, latents, cond, noise = _fixture(use_checkpoint=use_ckpt)
            out = staircase_rollout(denoiser, latents, cond, noise=noise, **kwargs)
            out.latents[:, :, out.grad_slice].pow(2).sum().backward()
            results[use_ckpt] = (
                out.latents.detach().clone(),
                {n: p.grad.clone() for n, p in denoiser.named_parameters() if p.grad is not None},
            )

        val_plain, grad_plain = results[False]
        val_ckpt, grad_ckpt = results[True]
        torch.testing.assert_close(val_ckpt, val_plain, rtol=0, atol=0)
        self.assertTrue(grad_plain)
        self.assertEqual(set(grad_ckpt), set(grad_plain))
        for name in grad_plain:
            torch.testing.assert_close(
                grad_ckpt[name], grad_plain[name], rtol=1e-4, atol=1e-6, msg=name
            )

    def test_no_grad_span_leaves_no_graph(self) -> None:
        denoiser, latents, cond, noise = _fixture()
        out = staircase_rollout(
            denoiser,
            latents,
            cond,
            total_len=TOTAL_LEN,
            history_len=1,
            num_steps=STEPS,
            ar_step=1,
            inflight_chunks=INFLIGHT,
            max_cache_chunks=MAX_CACHE,
            sink_frames=1,
            grad_outer_steps=0,
            noise=noise,
        )
        self.assertFalse(out.latents.requires_grad)
        self.assertEqual(out.graded_chunks, [])


if __name__ == "__main__":
    unittest.main()
