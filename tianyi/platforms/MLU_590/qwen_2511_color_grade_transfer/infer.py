"""Transfer color grading with Qwen Image Edit 2511 on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_2511_color_grade_transfer.infer import edit, load_pipeline
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/qwen_2511_color_grade_transfer/config.json"
)


if __name__ == "__main__":
    set_precision()
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        partial(edit, generator_device="mlu:0"),
        CONFIG,
        __doc__,
        image_count=2,
    )
