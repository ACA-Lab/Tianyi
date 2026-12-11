"""Generate panoramas with the 360 Diffusion LoRA on MLU590."""

import sys
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    from diffusers import PNDMScheduler, StableDiffusionPipeline
    from huggingface_hub import hf_hub_download

    base = config["base"]
    checkpoint = hf_hub_download(**base, filename=config["checkpoint_file"])
    original = hf_hub_download(**base, filename=config["original_config_file"])
    for filename in (
        *config["component_files"],
        "scheduler/scheduler_config.json",
        "unet/config.json",
        "vae/config.json",
    ):
        hf_hub_download(**base, filename=filename)

    pipe = StableDiffusionPipeline.from_single_file(
        checkpoint,
        original_config=original,
        config=Path(checkpoint).parent,
        torch_dtype=torch.float16,
        safety_checker=None,
        feature_extractor=None,
        local_files_only=True,
        scheduler=PNDMScheduler.from_config(config["scheduler"]),
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    return pipe.to("mlu:0")


def main():
    for backend in (
        "deepspeed",
        "xformers",
        "transformer_engine",
        "bitsandbytes",
        "apex",
    ):
        sys.modules[backend] = None

    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    config = (
        Path(__file__).resolve().parents[3]
        / "models/panorama_360_diffusion_lora/config.json"
    )
    run_cli(load_pipeline, config, __doc__)


if __name__ == "__main__":
    main()
