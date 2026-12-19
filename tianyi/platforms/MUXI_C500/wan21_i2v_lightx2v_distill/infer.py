"""Generate Wan2.1 I2V Step Distill videos on MetaX C500."""

import os
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def main():
    os.environ.update(PLATFORM="metax_cuda", DTYPE="BF16")
    from lightx2v.models.schedulers.wan.step_distill.scheduler import (
        WanStepDistillScheduler,
    )

    from tianyi.models.wan21_i2v_lightx2v_distill import infer

    prepare = WanStepDistillScheduler.prepare_latents

    def prepare_latents(scheduler, seed, latent_shape, dtype=torch.float32):
        prepare(scheduler, seed, latent_shape, dtype)
        # Match the A100 normal draw, including positive zero after adding the mean.
        latents = scheduler.latents
        values = normal(seed, latents.numel()) + 0.0
        latents.copy_(torch.from_numpy(values).view_as(latents))

    with patch.object(WanStepDistillScheduler, "prepare_latents", prepare_latents):
        infer.generate(
            Path(infer.__file__).with_name("config.json"),
            sampling_overrides={"modulate_type": "torch"},
        )


if __name__ == "__main__":
    main()
