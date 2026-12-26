"""Generate synthetic chest CT volumes with ConFlux on MetaX C500."""

import torch

from tianyi.models.conflux.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    main()
