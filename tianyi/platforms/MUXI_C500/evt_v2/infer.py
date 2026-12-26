"""Generate images with Evt V2 on MetaX C500."""

import torch

from tianyi.models.evt_v2.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
