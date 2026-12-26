"""Generate Dreambox Mix illustrations on MetaX C500."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.dreambox_mix import infer
from tianyi.models.stable_diffusion import load_sd15_single_file

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    infer.run_cli(
        partial(load_sd15_single_file, upcast_vae=False),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
