"""Cambricon device setup for the native FastWan DMD worker."""

import sys
from types import SimpleNamespace

import torch

from tianyi.platforms.MLU_590.precision import set_precision


def configure_optional_backends():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None


def set_worker_precision():
    set_precision()
    torch.set_num_threads(8)


def pred_noise_to_pred_video(pred_noise, noise_input_latent, timestep, scheduler):
    from fastvideo.models.utils import pred_noise_to_pred_video as predict

    # FastVideo computes the clean latent in FP64, which MLU590 cannot execute.
    schedule = SimpleNamespace(
        sigmas=scheduler.sigmas.cpu(), timesteps=scheduler.timesteps.cpu()
    )
    return predict(
        pred_noise.cpu(), noise_input_latent.cpu(), timestep.cpu(), schedule
    ).to(pred_noise.device)
