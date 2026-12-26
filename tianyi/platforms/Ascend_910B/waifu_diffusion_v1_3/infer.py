import numpy as np
import torch
from diffusers import PNDMScheduler
from numpy.core.multiarray import scalar

from tianyi.models.stable_diffusion import load_single_file
from tianyi.platforms.Ascend_910B.stable_diffusion import main


def load_pipeline(config, device):
    # The Lightning checkpoint includes NumPy float64 metadata.
    allowed = [
        (scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        type(np.dtype(np.float64)),
    ]
    with torch.serialization.safe_globals(allowed):
        return load_single_file(config, device=device, scheduler_class=PNDMScheduler)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main("waifu_diffusion_v1_3", load_pipeline)
