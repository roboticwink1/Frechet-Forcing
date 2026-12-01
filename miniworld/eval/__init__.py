"""Evaluation metrics and long-horizon rollout harnesses."""

from miniworld.eval.fvd import (
    DEFAULT_I3D_PATH,
    FVD_CLIP_FRAMES,
    compute_fvd,
    extract_i3d_features,
    frechet_distance,
    load_i3d,
)
from miniworld.eval.long_horizon import (
    DEFAULT_BUCKET_SECONDS,
    EvalSpec,
    LongEvalSummary,
    evaluate_long_horizon,
)
from miniworld.eval.manifold import (
    DEFAULT_DINO_MODEL,
    ManifoldProbe,
    ManifoldReference,
    decode_latents_to_01,
    fit_gaussian,
)
from miniworld.eval.metrics import (
    FrameMetrics,
    MetricSuite,
    aggregate_metrics,
    compute_lpips_series,
    compute_psnr_series,
    compute_ssim_series,
)
from miniworld.eval.paper import (
    PAPER_BIN_SPEC,
    PAPER_LATENT_BINS,
    block_change,
    count_reversals,
    flicker_stats,
    frame_of_latent,
    score_turns,
    summarise_aligned,
    summarise_droid,
    summarise_sekai,
)

__all__ = [
    "DEFAULT_BUCKET_SECONDS",
    "DEFAULT_DINO_MODEL",
    "DEFAULT_I3D_PATH",
    "EvalSpec",
    "FVD_CLIP_FRAMES",
    "FrameMetrics",
    "LongEvalSummary",
    "ManifoldProbe",
    "ManifoldReference",
    "MetricSuite",
    "aggregate_metrics",
    "compute_fvd",
    "compute_lpips_series",
    "compute_psnr_series",
    "compute_ssim_series",
    "decode_latents_to_01",
    "evaluate_long_horizon",
    "extract_i3d_features",
    "fit_gaussian",
    "frechet_distance",
    "load_i3d",
    "PAPER_BIN_SPEC",
    "PAPER_LATENT_BINS",
    "block_change",
    "count_reversals",
    "flicker_stats",
    "frame_of_latent",
    "score_turns",
    "summarise_aligned",
    "summarise_droid",
    "summarise_sekai",
]
