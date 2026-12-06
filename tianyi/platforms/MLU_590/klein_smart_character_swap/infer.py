"""Swap a subject's identity in a target photo on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli


def main():
    for backend in ("transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()

    from tianyi.models.flux2_klein.model import load_pipeline
    from tianyi.models.klein_smart_character_swap.infer import edit

    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        partial(load_pipeline, offload_device="mlu:0"),
        edit,
        models / "klein_smart_character_swap/config.json",
        __doc__,
        image_count=2,
    )


if __name__ == "__main__":
    main()
