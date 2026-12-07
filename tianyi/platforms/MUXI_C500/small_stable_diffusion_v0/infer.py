"""Generate images with Small Stable Diffusion v0 on MetaX C500."""

import torch

from tianyi.models.small_stable_diffusion_v0.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
