"""Generate Wan2.1 VACE clips on MetaX C500 with the A100 sampling settings."""

import torch

from tianyi.models.wan21_vace_1_3b.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
