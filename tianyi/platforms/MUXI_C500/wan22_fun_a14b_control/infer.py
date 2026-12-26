"""Generate pose-conditioned Wan2.2 Fun Control clips on MetaX C500."""

import os

from tianyi.models.wan22_fun_a14b_control.infer import main

if __name__ == "__main__":
    os.environ["VIDEOX_ATTENTION_TYPE"] = "FLASH_ATTENTION"
    main()
