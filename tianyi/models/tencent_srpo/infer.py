"""Generate with Tencent’s SRPO FLUX transformer."""

from pathlib import Path

import torch
from diffusers import FluxPipeline
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, offload_device="cuda", prepare_pipeline=None):
    pipe = FluxPipeline.from_pretrained(
        download_files(**config["base"]),
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        local_files_only=True,
    )
    weights = load_file(hf_hub_download(**config["transformer"]), device="cpu")
    pipe.transformer.load_state_dict(weights, strict=True)
    del weights
    if prepare_pipeline is not None:
        prepare_pipeline(pipe)
    pipe.enable_model_cpu_offload(device=offload_device)
    pipe.enable_vae_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
