"""Generate images with CyberRealistic Pony V10 on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/cyberrealistic_pony_v10_karras/config.json"
)


def main():
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    from tianyi.models.stable_diffusion_xl import load_pipeline

    set_precision()
    run_cli(partial(load_pipeline, device="mlu:0"), CONFIG, __doc__)


if __name__ == "__main__":
    main()
