"""Generate images with A Certain Model on MetaX C500."""

import torch

from tianyi.models.a_certain_model.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
