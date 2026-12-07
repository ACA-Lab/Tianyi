"""Generate images with the Shakker Live 3D LoRA on MetaX C500."""

import torch

from tianyi.models.shakker_flux_live_3d.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
