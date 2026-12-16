"""Generate portraits with Shakker AWPortrait-FL on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/shakker_awportrait_fl/config.json"
)


def load_pipeline(config):
    for module in ("xformers", "deepspeed", "transformer_engine"):
        sys.modules[module] = None

    import torch_mlu  # noqa: F401

    # Transformers casts T5 states back to FP16 before scaling by the norm weight.
    sys.modules["apex.normalization"] = None

    from tianyi.models.shakker_awportrait_fl.infer import load_pipeline as load_flux

    return load_flux(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
