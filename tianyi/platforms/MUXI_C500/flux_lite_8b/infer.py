"""Generate an image with FLUX.1 Lite 8B on a single device."""

from pathlib import Path

import torch
from diffusers import FluxPipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    path = snapshot_download(**config["checkpoint"])
    pipe = FluxPipeline.from_pretrained(
        path, torch_dtype=torch.bfloat16, local_files_only=True
    )
    return pipe.to("cuda")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).parents[3] / "models/flux_lite_8b/config.json",
        __doc__,
    )
