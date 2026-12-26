"""Extract a garment with CAT-Tryoff-FLUX on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.image_to_image import run_cli


def main():
    for backend in ("deepspeed", "transformer_engine"):
        sys.modules[backend] = None

    if not torch.mlu.is_available():
        sys.modules["xformers"] = None

    from diffusers.models.transformers import transformer_flux
    from tryoff_inference import run_inference

    from tianyi.models.catvton.model import extract, load_pipeline
    from tianyi.platforms.MLU_590.flux_rope import rotary_tables
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    run_cli(
        load_pipeline,
        partial(extract, partial(run_inference, device="mlu")),
        Path(__file__).resolve().parents[3] / "models/cat_tryoff_flux/config.json",
        __doc__,
        image_count=2,
        prompt_required=False,
    )


if __name__ == "__main__":
    main()
