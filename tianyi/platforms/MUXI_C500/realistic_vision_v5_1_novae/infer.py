"""Generate images with Realistic Vision V5.1 on MetaX C500."""

import torch

from tianyi.models.realistic_vision_v5_1_novae.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
