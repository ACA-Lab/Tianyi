"""Generate images with HassanBlend 1.4 on MetaX C500."""

import torch

from tianyi.models.hassanblend_1_4.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
