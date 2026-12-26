"""Run LiveArcaMix with the accepted MetaX math settings."""

import torch

from tianyi.models.live_arca_mix.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
