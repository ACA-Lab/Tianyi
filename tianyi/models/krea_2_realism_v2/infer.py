"""Generate images with the Krea 2 Turbo Realism V2 full-factor LoKr."""

from pathlib import Path

import torch
from diffusers import Krea2Pipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.krea2_native import parameter_name
from tianyi.models.lokr import merge_lokr
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = Krea2Pipeline.from_pretrained(
        snapshot_download(**config["base"]),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    merge_lokr(
        pipe.transformer,
        hf_hub_download(**config["adapter"]),
        parameter_name,
        scale=config["adapter_scale"],
    )
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
