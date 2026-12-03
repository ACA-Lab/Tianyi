"""Load FLUX.1 pipeline checkpoints for text-to-image inference."""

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


def load_pipeline(config):
    if "modelscope" in config:
        source = download_files(**config["modelscope"])
    else:
        source = Path(snapshot_download(**config["checkpoint"]))
    options = {"torch_dtype": getattr(torch, config["dtype"]), "local_files_only": True}
    components = {}
    if "transformer_file" in config:
        components["transformer"] = FluxTransformer2DModel.from_single_file(
            source / config["transformer_file"],
            config=str(source),
            subfolder="transformer",
            **options,
        )
    if config.get("upcast_vae"):
        components["vae"] = Float32Decoder.from_pretrained(
            source, subfolder="vae", **options
        )
    pipe = FluxPipeline.from_pretrained(source, **components, **options)
    if "scheduler" in config:
        pipe.scheduler = FlowMatchEulerDiscreteScheduler(**config["scheduler"])
    if config["cpu_offload"]:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    if config.get("upcast_vae"):
        pipe.vae.float()
    return pipe
