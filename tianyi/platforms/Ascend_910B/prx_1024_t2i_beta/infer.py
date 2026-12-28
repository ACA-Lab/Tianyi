"""Run PRX 1024 with the A100 position grid and initial noise."""

from tianyi.models.prx_1024_t2i_beta import infer
from tianyi.platforms.Ascend_910B.prx import cache_positions, initial_noise
from tianyi.platforms.Ascend_910B.stable_diffusion import main


def load_pipeline(config, *, device):
    pipe = infer.load_pipeline(config, device=device)
    return cache_positions(pipe, device)


def draw(seed, height, width):
    return initial_noise(seed, (1, 16, height // 8, width // 8))


if __name__ == "__main__":
    main("prx_1024_t2i_beta", load_pipeline, draw=draw)
