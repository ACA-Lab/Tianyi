"""Edit an image with QuantFunc Nunchaku Qwen-Image-Edit-2511."""

from functools import partial
from pathlib import Path

from diffusers import QwenImageEditPlusPipeline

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
            pipeline_class=QwenImageEditPlusPipeline,
            transformer_class=QwenTransformerWithTextLengths,
        ),
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
    )
