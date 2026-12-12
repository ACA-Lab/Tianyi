"""Edit an image with Nunchaku Qwen-Image-Edit on MLU590."""

from functools import partial
from pathlib import Path

from diffusers import QwenImageEditPipeline

from tianyi.models.image_to_image import run_cli
from tianyi.models.nunchaku_qwen_edit import edit
from tianyi.platforms.MLU_590.quantfunc_nunchaku_qwen_image_edit_2511.infer import (
    load_mlu_pipeline,
)

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/nunchaku_qwen_image_edit/config.json"
)


if __name__ == "__main__":
    run_cli(
        partial(load_mlu_pipeline, pipeline_class=QwenImageEditPipeline),
        edit,
        CONFIG,
        __doc__,
    )
