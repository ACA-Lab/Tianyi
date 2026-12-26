"""Dress a person in a reference garment with IMAGDressing-v1 on MetaX C500."""

from pathlib import Path

from tianyi.models.imagdressing import infer
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        infer.load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        image_count=2,
        prompt_required=False,
    )
