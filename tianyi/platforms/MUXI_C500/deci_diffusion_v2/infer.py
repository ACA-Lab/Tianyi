"""Generate images with DeciDiffusion v2.0 on MetaX C500."""

from pathlib import Path

import torch
from diffusers import DDIMScheduler, DiffusionPipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._philox import fp16_normal


def load_pipeline(config):
    snapshot = Path(
        snapshot_download(**config["checkpoint"], allow_patterns=config["files"])
    )
    pipe = DiffusionPipeline.from_pretrained(
        snapshot,
        custom_pipeline=str(snapshot / "pipeline.py"),
        torch_dtype=torch.float16,
        unet=None,
        safety_checker=None,
        local_files_only=True,
    )
    # The constructor creates an untrained FlexibleUNet and replaces the scheduler.
    pipe.unet = pipe.unet.from_pretrained(
        snapshot, subfolder="flexible_unet", torch_dtype=torch.float16
    )
    scheduler = dict(pipe.scheduler.config)
    scheduler.pop("_use_default_values", None)
    pipe.scheduler = DDIMScheduler.from_config(scheduler)
    return pipe.to("cuda:0")


def initial_latents(request):
    noise = fp16_normal(request["seed"], 0, (1, 4, 64, 64), fused_rounding=True)
    return {"latents": torch.from_numpy(noise).to("cuda:0")}


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        request_inputs=initial_latents,
    )
