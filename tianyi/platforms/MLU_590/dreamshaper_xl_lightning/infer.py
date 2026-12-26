"""Generate images with DreamShaper XL Lightning on MLU590."""

import torch

from tianyi.platforms.MLU_590.stable_diffusion_xl import run_pretrained

if __name__ == "__main__":
    torch.set_num_threads(8)
    run_pretrained("dreamshaper_xl_lightning", __doc__, upcast_vae=True)
