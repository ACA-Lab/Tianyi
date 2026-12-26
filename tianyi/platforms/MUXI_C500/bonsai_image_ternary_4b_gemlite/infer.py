"""Generate with the 2-bit Bonsai Image ternary model on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.bonsai_gemlite import run_cli
from tianyi.models.bonsai_image_ternary_4b_gemlite import infer

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    run_cli(Path(infer.__file__).with_name("config.json"), __doc__)
