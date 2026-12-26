"""Animate a reference image with Allegro TI2V on MetaX C500."""

import torch

from tianyi.models.allegro_ti2v.infer import main

if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    main()
