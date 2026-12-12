"""Generate images with AuraFlow v0.3 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/aura_flow_v0_3/config.json"


def load_pipeline(config):
    for module in ("deepspeed", "transformer_engine"):
        sys.modules[module] = None

    import torch

    from tianyi.models.aura_flow_pipeline import load_components
    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(4)
    set_precision()
    return load_components(config).to("mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline, CONFIG, __doc__, sampling_overrides={"generator_device": "mlu:0"}
    )
