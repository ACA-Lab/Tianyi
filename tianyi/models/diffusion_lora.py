"""Load a text-to-image LoRA on the archived FLUX.1-dev or SDXL base."""

import json
from pathlib import Path

import torch
from diffusers import DiffusionPipeline
from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    bases = json.loads(Path(__file__).with_name("lora_bases.json").read_text())
    base = bases[config["base"]]
    model = download_files(**base["checkpoint"])
    pipe = DiffusionPipeline.from_pretrained(
        model, torch_dtype=getattr(torch, base["torch_dtype"]), local_files_only=True
    )
    if base["cpu_offload"]:
        pipe.enable_model_cpu_offload()
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    if not base["cpu_offload"]:
        pipe.to("cuda:0")
    return pipe
