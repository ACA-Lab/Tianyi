"""Restore an all-in-focus photograph with Genfocus on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.genfocus_deblur import infer
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(
        infer.load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
