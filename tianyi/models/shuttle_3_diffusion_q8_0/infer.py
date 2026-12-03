"""Generate images with the Shuttle 3 Diffusion Q8_0 transformer."""

from pathlib import Path

import torch
from diffusers import FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    base = snapshot_download(**config["base"])
    transformer = FluxTransformer2DModel.from_single_file(
        hf_hub_download(**config["gguf"]),
        config=base,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
        local_files_only=True,
    )
    pipe = FluxPipeline.from_pretrained(
        base, transformer=transformer, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
