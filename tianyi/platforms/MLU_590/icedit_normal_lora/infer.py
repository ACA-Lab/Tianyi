"""Edit the right half of an ICEdit diptych on MLU590."""

import sys
from functools import partial
from importlib.resources import files

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.icedit_normal_lora.infer import edit, load_pipeline

    set_precision()
    config = files("tianyi.models.icedit_normal_lora") / "config.json"
    run_cli(partial(load_pipeline, device="mlu:0"), edit, config, __doc__)


if __name__ == "__main__":
    main()
