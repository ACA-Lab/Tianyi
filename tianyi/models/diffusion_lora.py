"""Load a text-to-image LoRA on the archived FLUX.1-dev or SDXL base."""

import json
from pathlib import Path

import torch
from diffusers import DiffusionPipeline, FluxPipeline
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


def load_pipeline(config, *, device=None, prepare_pipeline=None):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    return load_lora_pipeline(config, device=device, prepare_pipeline=prepare_pipeline)


def load_lora_pipeline(config, *, device=None, prepare_pipeline=None):
    pipe, cpu_offload = _load_base(config)
    if prepare_pipeline is not None:
        prepare_pipeline(pipe)
    if cpu_offload:
        pipe.enable_model_cpu_offload(device=device)
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    if not cpu_offload:
        pipe.to(device or "cuda:0")
    return pipe


def load_named_adapter(config, *, device="cuda:0"):
    pipe, cpu_offload = _load_base(config)
    adapter = Path(hf_hub_download(**config["lora"]))
    name = config["adapter_name"]
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name=name
    )
    pipe.set_adapters([name], adapter_weights=[1.0])
    if cpu_offload:
        pipe.enable_model_cpu_offload(device=device)
    else:
        pipe.to(device)
    return pipe


def load_offloaded_flux(config, *, device="cuda"):
    base = json.loads(Path(__file__).with_name("lora_bases.json").read_text())[
        "flux_1_dev"
    ]
    source = base["checkpoint"]
    weights = snapshot_download(
        source["repo_id"],
        revision=source["revision"],
        allow_patterns=list(source["files"]),
    )
    pipeline = FluxPipeline.from_pretrained(
        weights, torch_dtype=torch.bfloat16, local_files_only=True
    )
    adapter = Path(hf_hub_download(**config["lora"]))
    pipeline.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    pipeline.enable_model_cpu_offload(gpu_id=0, device=device)
    return pipeline


def load_fused_flux(config, *, device):
    pipe, _ = _load_base(config)
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    pipe.fuse_lora(lora_scale=config["lora_scale"])
    return pipe.to(device)


def load_fused_flux_cuda(config):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    return load_fused_flux(config, device="cuda:0")
