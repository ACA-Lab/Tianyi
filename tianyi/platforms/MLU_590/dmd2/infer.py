"""Generate images with the four-step DMD2 LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/dmd2/config.json"


def main():
    sys.modules.update(deepspeed=None, transformer_engine=None, xformers=None)
    import peft.tuners.lora.model as lora

    from tianyi.models.dmd2.infer import load_pipeline

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    set_precision()
    run_cli(partial(load_pipeline, device="mlu:0"), CONFIG, __doc__)


if __name__ == "__main__":
    main()
