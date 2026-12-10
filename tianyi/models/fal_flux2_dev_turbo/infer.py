"""Generate with the FLUX.2-dev Turbo LoRA and its eight published sigmas."""

from pathlib import Path

import torch
from diffusers import Flux2Pipeline

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, offload_device="cuda", prepare_pipeline=None):
    torch.set_num_threads(4)
    pipe = Flux2Pipeline.from_pretrained(
        download_files(**config["base"]),
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        local_files_only=True,
    )
    adapter = download_files(**config["adapter"])
    pipe.load_lora_weights(
        str(adapter),
        weight_name="flux.2-turbo-lora.safetensors",
        adapter_name="indexed",
    )
    pipe.set_adapters(["indexed"], adapter_weights=[1.0])
    if prepare_pipeline is not None:
        prepare_pipeline(pipe)
    pipe.enable_sequential_cpu_offload(device=offload_device)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
