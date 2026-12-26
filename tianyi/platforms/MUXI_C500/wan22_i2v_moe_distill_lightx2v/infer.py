"""Animate a reference image with Wan2.2 MoE Distill on MetaX C500."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal

from .encoder import encode
from .projection import project_time


def main():
    # Keep each clip's LightX2V caches and scheduler in a fresh process.
    if any(arg.split("=")[0] == "--requests" for arg in sys.argv[1:]):
        for request in read_requests(__doc__, image_conditioned=True):
            command = [sys.executable, "-m", __spec__.name]
            for key in ("image", "prompt", "seed", "output"):
                command.append(f"--{key}={request[key]}")
            subprocess.run(command, check=True)
        return

    os.environ.update(PLATFORM="metax_cuda", DTYPE="BF16", MKL_NUM_THREADS="8")
    from lightx2v.models.networks.wan.infer.pre_infer import WanPreInfer
    from lightx2v.models.schedulers.wan.step_distill.scheduler import (
        WanStepDistillScheduler,
    )
    from lightx2v.models.video_encoders.hf.wan.vae import WanVAE_

    from tianyi.models.wan22_i2v_moe_distill_lightx2v import infer

    prepare = WanStepDistillScheduler.prepare_latents
    pre_infer = WanPreInfer.infer
    vae_encode = WanVAE_.encode

    def prepare_latents(scheduler, seed, latent_shape, dtype=torch.float32):
        prepare(scheduler, seed, latent_shape, dtype)
        latents = scheduler.latents
        latents.copy_(torch.from_numpy(normal(seed, latents.numel())).view_as(latents))

    def project(module, weights, *args, **kwargs):
        return project_time(pre_infer, module, weights, *args, **kwargs)

    def condition(vae, *args, **kwargs):
        return encode(vae_encode, vae, *args, **kwargs)

    with (
        patch.object(WanStepDistillScheduler, "prepare_latents", prepare_latents),
        patch.object(WanPreInfer, "infer", project),
        patch.object(WanVAE_, "encode", condition),
    ):
        infer.generate(
            Path(infer.__file__).with_name("config.json"),
            save_video=infer.write_video,
            sampling_overrides={"modulate_type": "torch"},
        )


if __name__ == "__main__":
    main()
