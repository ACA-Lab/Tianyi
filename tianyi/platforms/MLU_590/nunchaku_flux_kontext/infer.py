"""Edit images with Nunchaku FLUX.1 Kontext on MLU590."""

from functools import partial
from pathlib import Path

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/nunchaku_flux_kontext/config.json"
)


def load_mlu_pipeline(config):
    from diffusers.pipelines.flux.pipeline_flux_kontext import (
        PREFERRED_KONTEXT_RESOLUTIONS,
    )

    from tianyi.models.nunchaku_flux_kontext.infer import load_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    pipe = load_pipeline(config, device="mlu")
    # Kontext appends the resized source to the output image tokens.
    stride = 2 * pipe.vae_scale_factor
    output_tokens = (pipe.default_sample_size // 2) ** 2
    pipe.transformer.transformer_blocks[0].m.image_token_counts = {
        output_tokens + (width // stride) * (height // stride)
        for width, height in PREFERRED_KONTEXT_RESOLUTIONS
    }
    return pipe


def main():
    import sys

    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    import torch_mlu  # noqa: F401

    from tianyi.models.image_to_image import run_cli
    from tianyi.models.nunchaku_flux_kontext.infer import edit

    run_cli(load_mlu_pipeline, partial(edit, generator_device="mlu"), CONFIG, __doc__)


if __name__ == "__main__":
    main()
