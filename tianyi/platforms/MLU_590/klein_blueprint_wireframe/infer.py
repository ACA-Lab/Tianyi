"""Apply the Blueprint Wireframe LoRA to a reference image on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    import peft.tuners.lora.model as lora

    from tianyi.models.klein_blueprint_wireframe import infer
    from tianyi.platforms.MLU_590.flux2_klein import use_cpu_positions

    set_precision()
    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    use_cpu_positions()
    run_cli(
        partial(infer.load_pipeline, offload_device="mlu:0"),
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
