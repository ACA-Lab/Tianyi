"""Generate Wan2.1 Fun V1.1 InP clips from text on MetaX C500."""

import os

from tianyi.models.wan21_fun_v11_1_3b_inp.infer import main

if __name__ == "__main__":
    os.environ["VIDEOX_ATTENTION_TYPE"] = "FLASH_ATTENTION"
    main()
