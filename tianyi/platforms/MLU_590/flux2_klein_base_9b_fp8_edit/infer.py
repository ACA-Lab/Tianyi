"""Edit an RGB reference with FLUX.2 Klein Base 9B FP8 on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    from tianyi.models.flux2_klein.model import edit
    from tianyi.models.flux2_klein_4b_fp8_edit.model import load_pipeline

    set_precision()
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        partial(load_pipeline, offload_device="mlu:0"),
        partial(edit, image_list=False, generator_device="mlu:0"),
        models / "flux2_klein_base_9b_fp8_edit" / "config.json",
        __doc__,
    )


if __name__ == "__main__":
    main()
