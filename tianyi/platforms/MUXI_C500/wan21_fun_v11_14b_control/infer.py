"""Generate Wan2.1 Fun V1.1 Control clips from text on MetaX C500."""

import os

import torch

from tianyi.models.wan21_fun_v11_14b_control.infer import main

if __name__ == "__main__":
    os.environ["VIDEOX_ATTENTION_TYPE"] = "FLASH_ATTENTION"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
