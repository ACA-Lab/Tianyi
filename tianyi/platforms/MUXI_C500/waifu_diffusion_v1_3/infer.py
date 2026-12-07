"""Generate images with Waifu Diffusion v1.3 on one MetaX C500."""

from pathlib import Path

import numpy as np
from diffusers import PNDMScheduler
from torch.serialization import safe_globals

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    # The published training checkpoint includes NumPy scalar metadata.
    with safe_globals([np.core.multiarray.scalar, np.dtype, np.dtypes.Float64DType]):
        return load_single_file(config, scheduler_class=PNDMScheduler)


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/waifu_diffusion_v1_3/config.json"
    )
    run_cli(load_pipeline, config, __doc__)
