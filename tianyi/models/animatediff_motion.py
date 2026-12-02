"""Load a motion adapter with the Realistic Vision base and external VAE."""

import torch
from diffusers import AnimateDiffPipeline, AutoencoderKL, MotionAdapter
from huggingface_hub import snapshot_download


def load_pipeline(config, *, scheduler_class):
    dtype = getattr(torch, config["dtype"])
    base = snapshot_download(**config["base"])
    motion = MotionAdapter.from_pretrained(
        snapshot_download(**config["motion"]),
        variant=config.get("motion_variant"),
        torch_dtype=dtype,
        local_files_only=True,
    )
    vae = AutoencoderKL.from_pretrained(
        snapshot_download(**config["vae"]), torch_dtype=dtype, local_files_only=True
    )
    pipe = AnimateDiffPipeline.from_pretrained(
        base, motion_adapter=motion, vae=vae, torch_dtype=dtype, local_files_only=True
    )
    pipe.scheduler = scheduler_class.from_pretrained(
        base,
        subfolder="scheduler",
        local_files_only=True,
        **config["scheduler_options"],
    )
    pipe.vae.enable_slicing()
    return pipe
