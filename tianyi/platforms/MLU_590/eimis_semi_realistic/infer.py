"""Generate images with EimisSemiRealistic v1.0 on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    from tianyi.models.eimis_semi_realistic.infer import main

    set_precision()
    main(device="mlu:0")
