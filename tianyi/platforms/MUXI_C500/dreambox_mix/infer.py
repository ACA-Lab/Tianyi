"""Generate Dreambox Mix illustrations on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.dreambox_mix import infer
from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.platforms.MUXI_C500._sd15_projections import use_fixed_projections


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pipe = load_sd15_single_file(config, upcast_vae=False)
    use_fixed_projections(pipe.unet)
    return pipe


if __name__ == "__main__":
    infer.run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
