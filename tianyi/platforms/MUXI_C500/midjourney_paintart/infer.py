"""Run Midjourney v4 PaintArt on MetaX C500."""

import torch

from tianyi.models.midjourney_paintart.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
