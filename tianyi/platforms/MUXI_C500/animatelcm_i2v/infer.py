"""Animate a source image with AnimateLCM-I2V on MetaX C500."""

import torch

from tianyi.models.animatelcm_i2v.infer import main

if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
