"""Decompose an image into four RGBA layers with Qwen-Image-Layered BF16."""

import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import accelerate.hooks
import torch
from diffusers import QwenImageLayeredPipeline
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.image_to_image import read_requests
from tianyi.models.qwen_image_layering import decompose


def load_pipeline(config, *, device="cuda"):
    checkpoint = snapshot_download(
        **config["checkpoint"],
        allow_patterns=[
            "model_index.json",
            "processor/*",
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "transformer/*",
            "vae/*",
        ],
    )
    pipe = QwenImageLayeredPipeline.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe._exclude_from_cpu_offload = ["text_encoder"]
    pipe.enable_sequential_cpu_offload(device=device)
    return pipe


def main(*, device="cuda"):
    requests = read_requests(__doc__, prompt_required=False)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load_pipeline(config, device=device)
    # Avoid emptying the device allocator after each tensor move during sequential offload.
    move = partial(accelerate.hooks.set_module_tensor_to_device, clear_cache=False)
    with patch.object(accelerate.hooks, "set_module_tensor_to_device", move):
        for request in requests:
            with Image.open(request["image"]) as source:
                decompose(
                    pipe,
                    config["sampling"],
                    source,
                    request["seed"],
                    Path(request["output"]),
                    device=device,
                )


if __name__ == "__main__":
    main()
