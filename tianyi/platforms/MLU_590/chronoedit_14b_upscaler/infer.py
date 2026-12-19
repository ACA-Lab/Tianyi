"""Upscale and edit one image with ChronoEdit 14B on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.chronoedit import edit_frame, load_pipeline

    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        partial(edit_frame, input_size=(384, 256), device="mlu:0"),
        models / "chronoedit_14b_upscaler/config.json",
        __doc__,
    )
