"""Generate images with FLUX.1-dev Abliterated on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/flux_1_dev_abliterated/config.json"
)


def load_pipeline(config):
    # Keep the Transformers T5 normalization and its FP32 wo projections.
    for module in ("apex", "deepspeed", "xformers", "transformer_engine"):
        sys.modules[module] = None

    from diffusers.utils import import_utils

    from tianyi.models.flux_checkpoint import load_pipeline as load_checkpoint
    from tianyi.platforms.MLU_590.precision import set_precision

    import_utils._flash_attn_available = False
    import_utils._flash_attn_3_available = False
    set_precision()
    return load_checkpoint(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
