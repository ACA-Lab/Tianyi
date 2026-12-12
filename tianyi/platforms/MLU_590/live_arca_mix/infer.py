"""Run LiveArcaMix on MLU590 with the embedded CLIP encoder."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    for module in ("transformer_engine", "xformers", "mistral_common", "deepspeed"):
        sys.modules[module] = None

    from tianyi.models.live_arca_mix.infer import load_pipeline as load_sd
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    return load_sd(config, device="mlu:0")


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/live_arca_mix/config.json"
    run_cli(load_pipeline, config, __doc__)
