"""Generate images with 360 Diffusion LoRA."""

from pathlib import Path

import torch
from diffusers import PNDMScheduler, StableDiffusionPipeline
from huggingface_hub import hf_hub_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    base = config["base"]
    checkpoint = hf_hub_download(**base, filename=config["checkpoint_file"])
    original_config = hf_hub_download(**base, filename=config["original_config_file"])
    for filename in config["component_files"]:
        hf_hub_download(**base, filename=filename)
    # Preserve the base checkpoint's embedded CLIP text encoder.
    pipe = StableDiffusionPipeline.from_single_file(
        checkpoint,
        original_config=original_config,
        config=Path(checkpoint).parent,
        torch_dtype=torch.float16,
        local_files_only=True,
        safety_checker=None,
        feature_extractor=None,
        scheduler=PNDMScheduler.from_config(config["scheduler"]),
    ).to("cuda:0")
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(adapter.parent, weight_name=adapter.name)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
