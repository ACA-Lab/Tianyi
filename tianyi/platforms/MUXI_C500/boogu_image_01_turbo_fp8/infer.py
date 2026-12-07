"""Generate images with Boogu Image 0.1 Turbo FP8 on MetaX C500."""

import builtins
import logging
from pathlib import Path
from unittest.mock import patch

import torch


def main():
    # The optional TorchAO import warning runs before Diffusers 0.36 binds its logger.
    logger = logging.getLogger("diffusers.quantizers.torchao")
    with patch.object(builtins, "logger", logger, create=True):
        from tianyi.models.boogu_image_01_turbo_fp8 import infer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    infer.run_cli(
        infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )


if __name__ == "__main__":
    main()
