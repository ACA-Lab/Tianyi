"""Generate figurine illustrations with PVC v2 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/pvc/config.json"


def load_mlu_pipeline(config):
    for module in (
        "apex",
        "bitsandbytes",
        "deepspeed",
        "transformer_engine",
        "xformers",
    ):
        sys.modules[module] = None

    import torch

    from tianyi.models.pvc.infer import load_pipeline
    from tianyi.platforms.MLU_590.group_norm import use_fp16_layer_norm
    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(4)
    set_precision()
    pipe = load_pipeline(config, device="mlu:0")
    use_fp16_layer_norm(pipe.unet, pipe.text_encoder)
    return pipe


if __name__ == "__main__":
    run_cli(load_mlu_pipeline, CONFIG, __doc__)
