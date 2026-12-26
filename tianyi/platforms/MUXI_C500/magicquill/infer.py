"""Run the MagicQuill editing pipeline on MetaX C500."""

import torch

from tianyi.models.magicquill.infer import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
