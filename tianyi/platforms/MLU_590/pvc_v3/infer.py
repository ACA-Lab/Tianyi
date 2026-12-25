"""Run PVC v3 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import load_pretrained

CONFIG = Path(__file__).resolve().parents[3] / "models/pvc_v3/config.json"


def load_pipeline(config):
    from tianyi.platforms.MLU_590.group_norm import use_fp16_layer_norm

    sys.modules.update(apex=None, bitsandbytes=None)
    pipe = load_pretrained(config)
    use_fp16_layer_norm(pipe.unet, pipe.text_encoder)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
