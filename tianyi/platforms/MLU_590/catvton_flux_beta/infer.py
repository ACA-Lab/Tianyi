"""Transfer an unpaired garment to a person with CATVTON-FLUX on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli


def main():
    for backend in ("deepspeed", "transformer_engine"):
        sys.modules[backend] = None

    from diffusers.models.transformers import transformer_flux
    from tryon_inference import run_inference

    from tianyi.models.catvton.model import load_pipeline, try_on
    from tianyi.platforms.MLU_590.flux_rope import rotary_tables
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    run_cli(
        load_pipeline,
        partial(try_on, partial(run_inference, device="mlu")),
        Path(__file__).resolve().parents[3] / "models/catvton_flux_beta/config.json",
        __doc__,
        image_count=3,
        prompt_required=False,
    )


if __name__ == "__main__":
    main()
