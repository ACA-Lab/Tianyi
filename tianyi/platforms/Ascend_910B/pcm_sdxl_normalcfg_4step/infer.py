import torch

from tianyi.models.pcm_sdxl_normalcfg_4step.infer import load_pipeline
from tianyi.platforms.Ascend_910B.noise import sfu_noise
from tianyi.platforms.Ascend_910B.sdxl import use_exact_geglu
from tianyi.platforms.Ascend_910B.stable_diffusion import main


def load(config, *, device):
    pipe = load_pipeline(config, device=device)
    use_exact_geglu(pipe.unet)
    return pipe


def draw(seed, height, width):
    return sfu_noise(
        (1, 4, height // 8, width // 8),
        generator=torch.Generator().manual_seed(seed),
        dtype=torch.float16,
        device="cpu",
    )


if __name__ == "__main__":
    main("pcm_sdxl_normalcfg_4step", load, draw=draw)
