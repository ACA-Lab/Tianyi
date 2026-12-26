"""Edit an RGB image with FLUX.2 Klein Base 4B on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.flux2_klein.model import edit, load_pipeline
from tianyi.models.flux2_klein_base_4b_edit import infer as a100
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, device="cuda:0"),
        edit,
        Path(a100.__file__).with_name("config.json"),
        __doc__,
    )
