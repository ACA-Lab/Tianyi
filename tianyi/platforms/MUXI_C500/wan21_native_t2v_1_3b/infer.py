"""Generate video with the native Wan2.1 sampler on MetaX C500."""

import torch

from tianyi.models.wan21_native_t2v_1_3b.infer import main

if __name__ == "__main__":
    torch.set_num_threads(8)
    with torch.no_grad():
        main()
