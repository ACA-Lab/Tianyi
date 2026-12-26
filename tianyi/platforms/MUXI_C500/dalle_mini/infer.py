"""Generate images with DALL-E Mini on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.dalle_jax import generate_image
from tianyi.models.dalle_mini import infer as reference
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.dalle_jax import load_pipeline

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, use_checkpoint_defaults=False),
        Path(reference.__file__).with_name("config.json"),
        __doc__,
        generate=generate_image,
    )
