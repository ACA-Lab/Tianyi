"""Load a text-to-image LoRA on the archived FLUX.1-dev or SDXL base."""

import json
from pathlib import Path

import torch
from diffusers import DiffusionPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.modelscope_files import download_files


def _load_base(config):
    bases = json.loads(Path(__file__).with_name("lora_bases.json").read_text())
    base = bases[config["base"]]
    if "base_checkpoint" in config:
        model = snapshot_download(
            **config["base_checkpoint"],
            allow_patterns=list(base["checkpoint"]["files"]),
        )
    else:
        model = download_files(**base["checkpoint"])
    pipe = DiffusionPipeline.from_pretrained(
        model,
        torch_dtype=getattr(torch, base["torch_dtype"]),
        local_files_only=True,
        **config.get("load_options", {}),
    )
    return pipe, base["cpu_offload"]


def load_pipeline(config, device="cuda:0"):
    torch.set_num_threads(4)
    if device == "cuda:0":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
    pipe, cpu_offload = _load_base(config)
    if cpu_offload and device == "cuda:0":
        pipe.enable_model_cpu_offload()
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    if not cpu_offload or device != "cuda:0":
        pipe.to(device)
    return pipe


def load_named_adapter(config, device="cuda:0"):
    pipe, cpu_offload = _load_base(config)
    adapter = Path(hf_hub_download(**config["lora"]))
    name = config["adapter_name"]
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name=name
    )
    pipe.set_adapters([name], adapter_weights=[1.0])
    if cpu_offload and device == "cuda:0":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    return pipe


def load_fused_adapter(config):
    torch.set_num_threads(4)
    pipe, cpu_offload = _load_base(config)
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    pipe.fuse_lora(lora_scale=config["lora_scale"])
    if cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda:0")
    return pipe
