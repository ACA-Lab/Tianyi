"""Transfer a reference garment with IDM-VTON on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli


def main():
    # The archived IDM-VTON runtime uses the standard Torch attention path.
    for backend in ("xformers", "deepspeed", "transformer_engine", "flash_attn"):
        sys.modules[backend] = None

    from tianyi.models.idm_vton.infer import edit, load_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        edit,
        Path(__file__).resolve().parents[3] / "models/idm_vton/config.json",
        __doc__,
        image_count=4,
    )


if __name__ == "__main__":
    main()
