"""Generate images with DreamShaper 8 on MLU590."""

import torch

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    torch.set_num_threads(8)
    run_pretrained("dreamshaper_8", __doc__)
