"""Generate images with Stable Diffusion 3.5 Large on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.stable_diffusion_3_5_large import infer
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
