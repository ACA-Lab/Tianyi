"""Generate images with Juggernaut XL v9 on MetaX C500."""

import torch

from tianyi.models.juggernaut_xl_v9.infer import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
