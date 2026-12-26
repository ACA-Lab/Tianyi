"""Run Animagine XL 3.1 with the verified MetaX precision settings."""

import torch

from tianyi.models.animagine_xl_3_1.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
