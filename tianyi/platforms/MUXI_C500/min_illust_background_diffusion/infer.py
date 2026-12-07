"""Generate Min Illust backgrounds on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.min_illust_background_diffusion import infer

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    infer.run_cli(
        infer.load_sd15_single_file,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
