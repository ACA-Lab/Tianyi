"""Generate images with Nucleus-Image on an A100."""

from pathlib import Path

import torch
from diffusers import NucleusMoEImagePipeline, TextKVCacheConfig
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_checkpoint(config):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    return NucleusMoEImagePipeline.from_pretrained(
        snapshot, torch_dtype=torch.bfloat16, local_files_only=True
    )


def load_pipeline(config):
    pipe = load_checkpoint(config)
    pipe.enable_model_cpu_offload(gpu_id=0)
    pipe.transformer.enable_cache(TextKVCacheConfig())
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
