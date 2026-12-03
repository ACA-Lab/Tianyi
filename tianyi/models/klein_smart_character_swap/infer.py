"""Swap a photographic subject’s identity using a separate reference face."""

from pathlib import Path

from tianyi.models.flux2_klein.model import edit_pair, load_pipeline
from tianyi.models.image_to_image import run_cli


def edit(pipe, request, sampling):
    prompt = "jhuangswap " + request["prompt"]
    edit_pair(pipe, {**request, "prompt": prompt}, sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=2,
    )
