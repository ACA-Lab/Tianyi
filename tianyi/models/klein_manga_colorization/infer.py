"""Colorize grayscale manga pages using a separate color reference with FLUX.2 Klein."""

from pathlib import Path

import torch

from tianyi.models.flux2_klein.model import edit_pair, load_pipeline
from tianyi.models.image_to_image import run_cli


def edit(pipe, request, sampling):
    request = {**request, "prompt": "mngclranm, " + request["prompt"]}
    edit_pair(pipe, request, sampling, size=(512, 512))


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(
        load_pipeline,
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=2,
    )


if __name__ == "__main__":
    main()
