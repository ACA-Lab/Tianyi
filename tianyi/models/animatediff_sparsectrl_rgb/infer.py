"""Animate a reference image with SparseCtrl RGB on frame zero."""

from pathlib import Path

import torch
from diffusers import (
    AnimateDiffSparseControlNetPipeline,
    AutoencoderKL,
    DPMSolverMultistepScheduler,
    MotionAdapter,
    SparseControlNetModel,
)
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps

from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    base = snapshot_download(**config["base"])
    scheduler = DPMSolverMultistepScheduler.from_pretrained(
        base,
        subfolder="scheduler",
        beta_schedule="linear",
        algorithm_type="dpmsolver++",
        use_karras_sigmas=True,
        local_files_only=True,
    )
    pipe = AnimateDiffSparseControlNetPipeline.from_pretrained(
        base,
        controlnet=SparseControlNetModel.from_pretrained(
            snapshot_download(**config["control"]), **options
        ),
        motion_adapter=MotionAdapter.from_pretrained(
            snapshot_download(**config["motion"]), **options
        ),
        vae=AutoencoderKL.from_pretrained(
            snapshot_download(**config["vae"]), **options
        ),
        scheduler=scheduler,
        **options,
    )
    pipe.vae.enable_slicing()
    return pipe


def load_cuda_pipeline(config):
    pipe = load_pipeline(config)
    # SparseCtrl samples the conditioning frame with the default CUDA generator.
    torch.cuda.manual_seed(config["posterior_seed"])
    return pipe


def conditioning_frames(image, sampling):
    size = (sampling["width"], sampling["height"])
    return {
        "conditioning_frames": ImageOps.fit(
            image, size, method=Image.Resampling.LANCZOS
        )
    }


if __name__ == "__main__":
    run_cli(
        load_cuda_pipeline,
        Path(__file__).with_name("config.json"),
        image_conditioned=True,
        prepare_condition=conditioning_frames,
    )
