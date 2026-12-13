"""Generate AB4.5 illustrations on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules.update(
        deepspeed=None,
        xformers=None,
        transformer_engine=None,
        bitsandbytes=None,
        apex=None,
    )
    from tianyi.models.ab4_5.infer import main

    set_precision()
    main(device="mlu:0")
