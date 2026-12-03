"""Generate with the Blue Eye Samurai adapter from DeverStyle's Krea 2 collection."""

from pathlib import Path

import torch
from diffusers import DiffusionPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = DiffusionPipeline.from_pretrained(
        snapshot_download(**config["base"]),
        custom_pipeline="/opt/tianyi/krea2-edit/outfit/pipeline.py",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=True,
    )
    pipe.load_lora_weights(hf_hub_download(**config["adapter"]))
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
