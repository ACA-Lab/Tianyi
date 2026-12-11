"""Generate images with Unico Castagna 2.0 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/unico_castagna_2/config.json"


def load_pipeline(config):
    for module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[module] = None

    import torch

    from tianyi.models.unico_castagna_2.infer import load_pipeline as load_checkpoint
    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(4)
    set_precision()
    return load_checkpoint(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
