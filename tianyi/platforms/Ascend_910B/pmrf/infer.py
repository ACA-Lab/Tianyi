"""Restore a face with PMRF's SwinIR estimate and rectified flow on Ascend 910B."""

import os
from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.pmrf import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


class RectifiedFlow(torch.nn.Module):
    def __init__(self, params):
        super().__init__()
        from utils.create_arch import create_arch

        self.mmse_model = create_arch(params["mmse_model_arch"])
        self.model = create_arch(params["arch"])
        self.noise_std = params["mmse_noise_std"]

    @torch.no_grad()
    def forward(self, condition, steps):
        estimate = self.mmse_model(condition).clip(0, 1)
        noise = normal_block(torch.initial_seed(), estimate.shape, 0)
        x = estimate + torch.from_numpy(noise).to(estimate.device) * self.noise_std

        dt = 1.0 / steps
        ones = torch.ones(x.shape[0], device=x.device)
        for i in range(steps):
            velocity = self.model(x, ones * (i / steps))
            x = x + velocity * dt
        return x.clip(0, 1).cpu()


def load_model(config, *, device="npu:0"):
    params, weights = infer.load_checkpoint(config)
    model = RectifiedFlow(params)
    # The release also includes training metrics with separate Inception networks.
    state = {
        k: v
        for k, v in weights.items()
        if not k.startswith(("fid.", "inception_score."))
    }
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


if __name__ == "__main__":
    os.environ.update(K_DIFFUSION_USE_COMPILE="0", K_DIFFUSION_USE_FLASH_2="0")
    use_fp32()
    run_cli(
        load_model,
        partial(infer.restore_image, device="npu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
