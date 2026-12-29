import os

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.platforms.Ascend_910B.stable_diffusion import cpu_multistep, main


def load(config, *, device):
    return cpu_multistep(load_sd15_single_file(config, device=device))


if __name__ == "__main__":
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    main("anything_v3_xiaolxl", load)
