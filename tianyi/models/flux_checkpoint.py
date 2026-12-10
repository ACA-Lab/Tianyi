"""Load FLUX.1 pipeline checkpoints for text-to-image inference."""

import json
from pathlib import Path

import torch
from diffusers import (
    FlowMatchEulerDiscreteScheduler,
    FluxPipeline,
    FluxTransformer2DModel,
)
from huggingface_hub import snapshot_download

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, device="cuda"):
    if "threads" in config:
        torch.set_num_threads(config["threads"])
    if "external_transformer" in config:
        bases = json.loads(Path(__file__).with_name("lora_bases.json").read_text())
        base = bases["flux_1_dev"]["checkpoint"]
        files = {
            name: digest
            for name, digest in base["files"].items()
            if not name.startswith("transformer/") or name == "transformer/config.json"
        }
        source = download_files(base["repo_id"], base["revision"], files)
        transformer_root = Path(snapshot_download(**config["external_transformer"]))
    elif "modelscope" in config:
        source = download_files(**config["modelscope"])
    else:
        source = Path(snapshot_download(**config["checkpoint"]))
    options = {"torch_dtype": getattr(torch, config["dtype"]), "local_files_only": True}
    components = {}
    if "transformer_file" in config:
        components["transformer"] = FluxTransformer2DModel.from_single_file(
            (transformer_root if "external_transformer" in config else source)
            / config["transformer_file"],
            config=str(source),
            subfolder="transformer",
            **options,
        )
    elif "external_transformer" in config:
        components["transformer"] = FluxTransformer2DModel.from_pretrained(
            transformer_root, **options
        )
    if config.get("upcast_vae"):
        components["vae"] = Float32Decoder.from_pretrained(
            source, subfolder="vae", **options
        )
    pipe = FluxPipeline.from_pretrained(source, **components, **options)
    if "scheduler" in config:
        pipe.scheduler = FlowMatchEulerDiscreteScheduler(**config["scheduler"])
    if config["cpu_offload"]:
        offload = {} if device == "cuda" else {"device": device}
        pipe.enable_model_cpu_offload(**offload)
    else:
        pipe.to(device)
    if config.get("upcast_vae"):
        pipe.vae.float()
    return pipe
