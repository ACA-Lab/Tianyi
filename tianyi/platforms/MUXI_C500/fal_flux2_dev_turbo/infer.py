"""Generate images with FLUX.2-dev Turbo on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.fal_flux2_dev_turbo import infer as reference
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(
        reference.load_pipeline,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
    )
