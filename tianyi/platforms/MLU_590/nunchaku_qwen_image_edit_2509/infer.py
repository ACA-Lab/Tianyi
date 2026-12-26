"""Edit an image with Nunchaku Qwen-Image-Edit-2509 on MLU590."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.quantfunc_nunchaku_qwen_image_edit_2511.infer import (
    edit,
    load_mlu_pipeline,
)

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/nunchaku_qwen_image_edit_2509/config.json"
)


if __name__ == "__main__":
    run_cli(load_mlu_pipeline, edit, CONFIG, __doc__)
