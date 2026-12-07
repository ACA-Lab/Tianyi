"""Generate images with Supermarionation on MetaX C500."""

import torch

from tianyi.models.supermarionation.infer import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
