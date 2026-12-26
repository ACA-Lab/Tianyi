"""Generate images with DreamShaper XL v2 Turbo on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli


def main():
    for module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[module] = None

    import torch_mlu  # noqa: F401

    from tianyi.models.stable_diffusion_xl import load_pipeline

    config = (
        Path(__file__).resolve().parents[3]
        / "models/dreamshaper_xl_v2_turbo/config.json"
    )
    run_cli(partial(load_pipeline, device="mlu:0"), config, __doc__)


if __name__ == "__main__":
    main()
