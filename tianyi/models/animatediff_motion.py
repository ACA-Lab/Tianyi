"""Load a motion adapter with its Stable Diffusion base and scheduler."""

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
    components = {"motion_adapter": motion}
    if "vae" in config:
        components["vae"] = AutoencoderKL.from_pretrained(
            snapshot_download(**config["vae"]), torch_dtype=dtype, local_files_only=True
        )
    pipe = AnimateDiffPipeline.from_pretrained(
        base, **components, torch_dtype=dtype, local_files_only=True
    )
    pipe.scheduler = scheduler_class.from_pretrained(
        base,
        subfolder="scheduler",
        local_files_only=True,
        **config["scheduler_options"],
    )
    pipe.vae.enable_slicing()
    return pipe
