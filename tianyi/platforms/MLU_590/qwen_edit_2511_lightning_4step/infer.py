"""Edit an RGB reference with Qwen Image Edit 2511 Lightning on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_2511_lightning_4step.infer import load_pipeline
from tianyi.models.qwen_image_edit_2511.infer import edit
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    model = (
        Path(__file__).resolve().parents[3]
        / "models"
        / "qwen_edit_2511_lightning_4step"
    )
    run_cli(
        partial(load_pipeline, device="mlu:0"), edit, model / "config.json", __doc__
    )
