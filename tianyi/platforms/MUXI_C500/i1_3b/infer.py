"""Generate 1024 × 1024 images with i1-3B on MetaX C500."""

from pathlib import Path

from tianyi.models.i1_3b import infer
from tianyi.models.text_to_image import run_cli

from .blocks import install


def load_pipeline(config):
    pipeline = infer.load_pipeline(config)
    model, _, encoder, _ = pipeline
    install(model, encoder)
    return pipeline


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=infer.generate_image,
    )
