"""Run the XLabs anime LoRA with FLUX.1-dev on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.xlabs_flux_anime_lora import infer

    set_precision()
    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=infer.generate,
    )
