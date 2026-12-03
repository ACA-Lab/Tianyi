"""Load a motion adapter with its Stable Diffusion base and scheduler."""

from pathlib import Path

import torch
from diffusers import AnimateDiffPipeline, AutoencoderKL, DDIMScheduler, MotionAdapter
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.modelscope_files import download_files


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


def load_single_file(config):
    base = Path(snapshot_download(**config["checkpoint"]))
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    adapter = MotionAdapter.from_single_file(
        hf_hub_download(**config["motion"]),
        config=snapshot_download(**config["motion_config"]),
        low_cpu_mem_usage=False,
        **options,
    )
    pipe = AnimateDiffPipeline.from_single_file(
        str(base / "v1-5-pruned-emaonly.safetensors"),
        motion_adapter=adapter,
        original_config_file=str(base / "v1-inference.yaml"),
        config=str(download_files(**config["pipeline_config"])),
        **options,
    )
    pipe.scheduler = DDIMScheduler.from_config(
        pipe.scheduler.config,
        clip_sample=False,
        beta_schedule="linear",
        timestep_spacing="linspace",
        steps_offset=1,
    )
    return pipe
