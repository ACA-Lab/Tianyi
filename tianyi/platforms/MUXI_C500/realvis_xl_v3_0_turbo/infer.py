"""Run RealVisXL v3.0 Turbo with the MetaX precision settings."""

import torch

from tianyi.models.realvis_xl_v3_0_turbo.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
