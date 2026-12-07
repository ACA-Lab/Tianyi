"""Generate classic animation illustrations on MetaX C500."""

import torch

from tianyi.models.classic_anim_diffusion.infer import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
