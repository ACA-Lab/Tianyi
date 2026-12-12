"""Generate a Latin font atlas from an Aa style reference."""

import json
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline

from tianyi.models.flux2_klein.model import edit
from tianyi.models.image_to_image import read_requests
from tianyi.models.kontext_dev.model import apply_lora
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, offload_device=None):
    torch.set_num_threads(4)
    base = download_files(**config["base"])
    pipe = Flux2KleinPipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    apply_lora(pipe, config["lora"])
    pipe.enable_sequential_cpu_offload(device=offload_device)
    return pipe


def main(offload_device=None):
    requests = read_requests(__doc__, prompt_required=False)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load_pipeline(config, offload_device=offload_device)
    for request in requests:
        if request.get("prompt") is None:
            request["prompt"] = config["prompt"]
        edit(pipe, request, config["sampling"], generator_device="cpu")


if __name__ == "__main__":
    main()
