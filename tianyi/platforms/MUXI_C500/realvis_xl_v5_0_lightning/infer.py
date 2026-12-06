"""Run RealVisXL v5.0 Lightning with the MetaX precision settings."""

import torch

from tianyi.models.realvis_xl_v5_0_lightning.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
