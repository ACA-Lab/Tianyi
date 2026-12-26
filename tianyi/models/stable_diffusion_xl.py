"""Load a Diffusers SDXL pipeline from published components or a single checkpoint."""

from pathlib import Path

import diffusers
import torch
from diffusers import StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.autoencoder import Float32Decoder

# Single-file checkpoints share the SDXL base configuration and CLIP dependencies.
BASE_CONFIG = {
    "repo_id": "stabilityai/stable-diffusion-xl-base-1.0",
    "revision": "47cd5302d866fa60cf8fb81f0e34d42e38f6100c",
    "allow_patterns": [
        "model_index.json",
        "scheduler/scheduler_config.json",
        "unet/config.json",
        "vae/config.json",
        "text_encoder/config.json",
        "text_encoder/model.safetensors",
        "text_encoder_2/config.json",
        "text_encoder_2/model.safetensors",
        "tokenizer/merges.txt",
        "tokenizer/special_tokens_map.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/vocab.json",
        "tokenizer_2/merges.txt",
        "tokenizer_2/special_tokens_map.json",
        "tokenizer_2/tokenizer_config.json",
        "tokenizer_2/vocab.json",
    ],
}


def load_pipeline(
    config, device="cuda:0", *, upcast_vae=False, single_file_config=None
):
    cpu_threads = config.get("cpu_threads", 4)
    if cpu_threads is not None:
        torch.set_num_threads(cpu_threads)
    repo = config["checkpoint"]
    options = {
        "local_files_only": True,
        "torch_dtype": getattr(torch, config["torch_dtype"]),
        **config["load_options"],
    }
    if "filename" in repo:
        checkpoint = hf_hub_download(**repo)
        base = single_file_config or snapshot_download(**BASE_CONFIG)
        if upcast_vae:
            options["vae"] = Float32Decoder.from_single_file(
                checkpoint, config=base, subfolder="vae", **options
            )
        pipe = StableDiffusionXLPipeline.from_single_file(
            checkpoint, config=base, **options
        )
    else:
        checkpoint = snapshot_download(**repo, allow_patterns=config["component_files"])
        pipeline_dir = Path(checkpoint) / config.get("subfolder", "")
        if upcast_vae:
            options["vae"] = Float32Decoder.from_pretrained(
                pipeline_dir, subfolder="vae", **options
            )
        pipe = StableDiffusionXLPipeline.from_pretrained(pipeline_dir, **options)
    if upcast_vae:
        pipe.vae.float()
        pipe.vae.register_to_config(force_upcast=False)
    pipe = pipe.to(device)
    if "scheduler" in config:
        scheduler = config["scheduler"]
        cls = getattr(diffusers, scheduler["class"])
        pipe.scheduler = cls.from_config(pipe.scheduler.config, **scheduler["settings"])
    return pipe


def load_lora_pipeline(config, device="cuda:0", *, upcast_vae=False):
    pipe = load_pipeline(config, device="cpu", upcast_vae=upcast_vae)
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    return pipe.to(device)
