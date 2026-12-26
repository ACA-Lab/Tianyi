"""Run the native Phantom-Wan 1.3B sampler on MetaX C500."""

import torch

from tianyi.models.phantom_wan_1_3b.infer import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        main()
