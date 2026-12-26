"""Run Cool Japan Diffusion 2.1.0 on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    from tianyi.models.cool_japan_diffusion_2_1_0.infer import main

    set_precision()
    main(device="mlu:0")
