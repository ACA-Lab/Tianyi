"""Generate an image with Segmind Vega on MLU590."""

import torch

from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.stable_diffusion_xl import run_pretrained

if __name__ == "__main__":
    torch.set_num_threads(8)
    set_precision()
    run_pretrained("segmind_vega", __doc__)
