"""Generate images with Segmind Small-SD on MetaX C500."""

import torch

from tianyi.models.small_sd.infer import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
