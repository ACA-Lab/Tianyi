"""Generate images with FLUX.1-dev Abliterated v2 on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.flux_1_dev_abliterated_v2 import infer
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
