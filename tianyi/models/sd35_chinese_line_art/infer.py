"""Generate images with SD3.5 Chinese Line Art."""

from pathlib import Path

import torch
from diffusers import StableDiffusion3Pipeline
from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    base = download_files(**config["base"])
    pipe = StableDiffusion3Pipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.enable_model_cpu_offload(device=device)
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
