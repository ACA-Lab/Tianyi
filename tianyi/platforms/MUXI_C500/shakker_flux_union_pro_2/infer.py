"""Run FLUX.1-dev ControlNet Union Pro 2.0 with Canny guidance on MetaX C500."""

from pathlib import Path

from tianyi.models.flux_controlnet import generate_with_condition
from tianyi.models.shakker_flux_union_pro_2 import infer
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        infer.load_components,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=generate_with_condition,
    )
