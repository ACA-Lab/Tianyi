"""Edit with Peter Omallet's Qwen Image Edit InScene adapter."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import edit_rgb, load_original


def edit(pipe, request, sampling):
    edit_rgb(
        pipe,
        request,
        sampling,
        prompt_prefix="Show a different image in the same scene of: ",
        size=(sampling["width"], sampling["height"]),
    )


if __name__ == "__main__":
    run_cli(load_original, edit, Path(__file__).with_name("config.json"), __doc__)
