"""Run the Gf_style latent upscale preset on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    from tianyi.models.gf_style_author.infer import main

    set_precision()
    main(device="mlu:0")
