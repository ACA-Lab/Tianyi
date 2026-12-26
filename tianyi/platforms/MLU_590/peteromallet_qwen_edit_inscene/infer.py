"""Edit a scene with the Qwen Image Edit InScene LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/peteromallet_qwen_edit_inscene/config.json"
)


def main():
    for backend in ("bitsandbytes", "deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.peteromallet_qwen_edit_inscene.infer import edit, load_original
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    run_cli(partial(load_original, device="mlu:0"), edit, CONFIG, __doc__)


if __name__ == "__main__":
    main()
