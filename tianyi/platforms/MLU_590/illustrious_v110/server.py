"""Run the Illustrious Euler sampler on MLU590."""

from tianyi.platforms.MLU_590.comfy_sdxl import install_operators, with_unet_convolution
from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare():
    from comfy.k_diffusion import sampling

    install_operators()
    sampling.sample_euler = with_unet_convolution(sampling.sample_euler)


if __name__ == "__main__":
    run(prepare)
