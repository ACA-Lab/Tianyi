"""Generate images on C500 with the SDXL base linked by Apple's Core ML release."""

from pathlib import Path

import torch

from tianyi.models.apple_sdxl_base_cuda import infer
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    run_cli(infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
