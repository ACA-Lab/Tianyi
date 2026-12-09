"""Generate Mochi 1 Preview videos on MetaX C500."""

import torch

from tianyi.models.mochi_1_preview.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
