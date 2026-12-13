"""Extract a garment from a person image and an agnostic mask on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.cat_tryoff_flux import infer
from tianyi.models.catvton.model import extract, load_pipeline
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(extract, infer.run_inference),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        image_count=2,
        prompt_required=False,
    )
