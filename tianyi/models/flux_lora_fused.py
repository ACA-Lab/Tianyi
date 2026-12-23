"""Fuse a FLUX.1-dev LoRA at the configured scale before moving the pipeline to CUDA."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from tianyi.models.diffusion_lora import _load_base


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe, _ = _load_base(config)
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    pipe.fuse_lora(lora_scale=config["lora_scale"])
    return pipe.to("cuda:0")
