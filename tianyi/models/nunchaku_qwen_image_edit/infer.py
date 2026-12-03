"""Edit an image with Nunchaku Qwen-Image-Edit."""

from functools import partial
from pathlib import Path

from diffusers import QwenImageEditPipeline

from tianyi.models.image_to_image import run_cli
from tianyi.models.nunchaku_qwen_edit import (
    QwenTransformerWithTextLengths,
    edit,
    load_pipeline,
)

if __name__ == "__main__":
    run_cli(
        partial(
            load_pipeline,
            pipeline_class=QwenImageEditPipeline,
            transformer_class=QwenTransformerWithTextLengths,
        ),
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
    )
