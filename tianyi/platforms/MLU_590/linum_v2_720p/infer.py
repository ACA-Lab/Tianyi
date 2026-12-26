"""Generate Linum-v2 clips with the A100 sampler on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    sys.modules["transformer_engine"] = None

    from tianyi.models.linum_v2_720p.infer import main

    set_precision()
    main(device="mlu")
