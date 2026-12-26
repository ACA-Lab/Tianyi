"""Generate images with Playground v2.5 on MetaX C500."""

import torch

from tianyi.models.playground_v2_5.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
