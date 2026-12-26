"""Generate a Stable Diffusion 1.5 image from an OpenPose map on MLU590."""

from functools import partial
from pathlib import Path

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.controlnet import configure


def generate(pipe, request, sampling):
    from tianyi.models.sd15_controlnet.coco import generate as generate_pose

    # UniPC uses a single FP16 draw for the 512 × 512 image.
    noise, _ = normal_noise(request["seed"], 4 * 64 * 64)
    latents = torch.from_numpy(noise.astype("float16")).reshape(1, 4, 64, 64)
    generate_pose(
        pipe,
        request,
        {**sampling, "latents": latents.to("mlu:0")},
        generator_device="mlu:0",
    )


def main():
    configure()
    from diffusers.schedulers.scheduling_unipc_multistep_coefficients_mlu import (
        UniPCMultistepScheduler,
    )

    from tianyi.models.image_to_image import run_cli
    from tianyi.models.sd15_controlnet.coco import load_pipeline
    from tianyi.models.sd_controlnet_openpose_coco25 import infer

    run_cli(
        partial(load_pipeline, device="mlu:0", scheduler_class=UniPCMultistepScheduler),
        generate,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
