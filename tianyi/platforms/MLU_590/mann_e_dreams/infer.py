"""Generate images with Mann-E Dreams on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/mann_e_dreams/config.json"


def load_mlu_pipeline(config):
    for module in (
        "deepspeed",
        "xformers",
        "transformer_engine",
        "bitsandbytes",
        "apex",
    ):
        sys.modules[module] = None

    from tianyi.models.stable_diffusion_xl import load_pipeline
    from tianyi.platforms.MLU_590.group_norm import use_fp16_layer_norm
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    pipe = load_pipeline(config, device="mlu:0")
    use_fp16_layer_norm(pipe.unet, pipe.text_encoder, pipe.text_encoder_2)
    return pipe


if __name__ == "__main__":
    run_cli(load_mlu_pipeline, CONFIG, __doc__)
