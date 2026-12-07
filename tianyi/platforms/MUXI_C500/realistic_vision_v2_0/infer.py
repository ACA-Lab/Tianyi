"""Generate images with Realistic Vision v2.0 on MetaX C500."""

import torch

from tianyi.models.realistic_vision_v2_0.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
