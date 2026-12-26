"""Generate images with Tencent's SRPO transformer on MLU590."""

from functools import partial
from pathlib import Path

from diffusers.models.transformers import transformer_flux

from tianyi.models.tencent_srpo.infer import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_model_offload import prepare_native_pipeline
from tianyi.platforms.MLU_590.flux_rope import rotary_tables


def main():
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    config = Path(__file__).resolve().parents[3] / "models/tencent_srpo/config.json"
    run_cli(
        partial(
            load_pipeline,
            offload_device="mlu:0",
            prepare_pipeline=prepare_native_pipeline,
        ),
        config,
        __doc__,
    )


if __name__ == "__main__":
    main()
