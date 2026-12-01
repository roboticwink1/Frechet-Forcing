"""Fréchet Forcing post-training package."""

from miniworld.posttrain.fd_loss import FDJudge, MomentEMA, fd_loss, frechet_distance, load_judge, psd_sqrt
from miniworld.posttrain.fd_roll import (
    FDRollConfig,
    LatentRollConfig,
    fd_roll_loss,
    hybrid_roll_loss,
    latent_roll_loss,
    warm_start_hybrid_moments,
    warm_start_latent_moments,
    warm_start_moments,
)
from miniworld.posttrain.latent_fd import LatentFDJudge, fit_reference, latent_fd_loss, load_latent_judge
from miniworld.posttrain.selfroll import SelfRollConfig, selfroll_loss
from miniworld.posttrain.staircase_rollout import StaircaseOutput, staircase_rollout

__all__ = [
    "FDJudge",
    "FDRollConfig",
    "LatentFDJudge",
    "LatentRollConfig",
    "MomentEMA",
    "SelfRollConfig",
    "StaircaseOutput",
    "fd_loss",
    "fd_roll_loss",
    "fit_reference",
    "frechet_distance",
    "hybrid_roll_loss",
    "latent_fd_loss",
    "latent_roll_loss",
    "load_judge",
    "load_latent_judge",
    "psd_sqrt",
    "selfroll_loss",
    "staircase_rollout",
    "warm_start_hybrid_moments",
    "warm_start_latent_moments",
    "warm_start_moments",
]
