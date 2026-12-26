"""Generate images with Replicant v2.0 on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    from tianyi.models.replicant_v2_0.infer import main

    set_precision()
    main(device="mlu:0")
