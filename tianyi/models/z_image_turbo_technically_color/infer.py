"""Generate with Technically Color Z-Image-Turbo."""

from pathlib import Path

import torch
from diffusers import ZImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli
from tianyi.models.z_image_lora import load_rank_scaled_lora


def load_pipeline(config, *, offload=True):
    torch.set_num_threads(4)
    pipe = ZImagePipeline.from_pretrained(
        snapshot_download(**config["base"]),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    adapter = hf_hub_download(**config["adapter"])
    load_rank_scaled_lora(pipe, adapter, "technically_color")
    if offload:
        pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
