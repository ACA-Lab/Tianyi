"""Run PRXPixel with the A100 position grid and initial noise."""

from tianyi.models.prxpixel_t2i import infer
from tianyi.platforms.Ascend_910B.prx import cache_positions, initial_noise
from tianyi.platforms.Ascend_910B.stable_diffusion import main


def load_pipeline(config, *, device):
    pipe = infer.load_pipeline(config, offload_device=device)
    return cache_positions(pipe, device)


def draw(seed, height, width):
    # PRXPixel only applies noise_scale when it draws its own latents.
    return initial_noise(seed, (1, 3, height, width)).mul_(2.0)


if __name__ == "__main__":
    main("prxpixel_t2i", load_pipeline, draw=draw)
