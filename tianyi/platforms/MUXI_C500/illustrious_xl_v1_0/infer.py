"""Generate images with Illustrious XL v1.0 on MetaX C500."""

import torch

from tianyi.models.illustrious_xl_v1_0.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
