"""Generate an image with AWPortrait XL v1.1 on MLU590."""

import sys
from functools import partial

from tianyi.models.awportrait_xl.infer import CONFIG, load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for optional in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[optional] = None
    set_precision()
    run_cli(partial(load_pipeline, device="mlu:0"), CONFIG, __doc__)


if __name__ == "__main__":
    main()
