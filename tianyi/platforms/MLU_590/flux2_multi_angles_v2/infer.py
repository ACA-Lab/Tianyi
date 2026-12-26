"""Edit a reference with the FLUX.2 Multi-Angles LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for backend in ("bitsandbytes", "deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    set_precision()

    from tianyi.models.flux2_multi_angles_v2 import infer
    from tianyi.models.image_to_image import run_cli

    run_cli(
        partial(infer.load_pipeline, offload_device="mlu:0"),
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
