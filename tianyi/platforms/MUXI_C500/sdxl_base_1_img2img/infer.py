"""Run Stable Diffusion XL Base 1.0 image-to-image on MetaX C500."""

import torch

from tianyi.models.sdxl_base_1_img2img.infer import main

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
