"""Edit an image with the Qwen Image Edit InSubject LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/qwen_edit_insubject/config.json"


def main():
    for backend in ("bitsandbytes", "deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.qwen_edit_insubject.infer import edit, load_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    run_cli(partial(load_pipeline, device="mlu:0"), edit, CONFIG, __doc__)


if __name__ == "__main__":
    main()
