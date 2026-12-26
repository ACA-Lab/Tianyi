"""Start each Sulphur sampler at the beginning of the same A100 noise stream."""

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.comfy_z_image_server import run


def draw_noise(seed, count, offset):
    values, offset = normal_noise(seed, count, offset)
    # CUDA adds the mean even for a zero-centered distribution.
    values += 0.0
    return values, offset


def prepare():
    from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler

    install_sampler(draw_noise, name="sample_euler_ancestral_cfg_pp")
    install_sampler(draw_noise, name="sample_lcm")


if __name__ == "__main__":
    run(prepare)
