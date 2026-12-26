"""Load a learned token into a published Stable Diffusion 2.x base."""

import json
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.modelscope_files import download_files
from tianyi.models.textual_inversion import load_embedding


def load_pipeline(config, *, device="cuda:0", upcast_vae=False, scheduler_class=None):
    weight_format = config.get("base_weight_format", "bin")
    if "base" in config:
        snapshot = download_files(**config["base"])
    else:
        base = json.loads(
            Path(__file__).with_name("sd21_textual_inversion_base.json").read_text()
        )
        snapshot = download_files(
            base["repo_id"],
            base["revision"],
            {**base["files"], **base["weights"][weight_format]},
        )
    components = {}
    if scheduler_class is not None:
        components["scheduler"] = scheduler_class.from_config(config["scheduler"])
    if upcast_vae:
        vae = Float32Decoder.from_pretrained(
            snapshot,
            subfolder="vae",
            torch_dtype=torch.float16,
            local_files_only=True,
            use_safetensors=weight_format == "safetensors",
            variant=config.get("variant"),
        )
        vae.register_to_config(force_upcast=False)
        components["vae"] = vae
    pipe = StableDiffusionPipeline.from_pretrained(
        snapshot,
        local_files_only=True,
        torch_dtype=torch.float16,
        safety_checker=None,
        use_safetensors=weight_format == "safetensors",
        variant=config.get("variant"),
        **components,
    )
    if upcast_vae:
        pipe.vae.float()
    pipe.to(device)
    load_embedding(pipe, config["embedding"], config["token"])
    return pipe
