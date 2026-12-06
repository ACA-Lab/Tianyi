"""Run Emi with the accepted MetaX precision settings."""

import torch

from tianyi.models.emi.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    main()
