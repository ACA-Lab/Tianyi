"""Run CATVTON-FLUX beta with a person, mask and garment on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.catvton.model import load_pipeline, try_on
from tianyi.models.catvton_flux_beta import infer
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(try_on, infer.run_inference),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        image_count=3,
        prompt_required=False,
    )
