"""Generate images with BitDance-14B-16x on two MetaX C500 GPUs."""

from pathlib import Path

import torch

from tianyi.models.bitdance import run
from tianyi.models.bitdance_14b_16x import infer

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run(Path(infer.__file__).with_name("config.json"), __doc__)
