"""Generate images with QuantFunc Nunchaku Qwen-Image-2512 Best Quality INT4."""

from functools import partial
from pathlib import Path

from diffusers import QwenImagePipeline

from tianyi.models.nunchaku_qwen_edit import (
    QwenTransformerWithTextLengths,
    load_pipeline,
)
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(
            load_pipeline,
            pipeline_class=QwenImagePipeline,
            transformer_class=QwenTransformerWithTextLengths,
        ),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
