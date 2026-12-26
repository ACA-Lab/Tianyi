"""Run the two small UniPC coefficient solves on CPU for MLU590."""

from tianyi.platforms.MLU_590.comfy_unipc import install, solve_on_cpu
from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare_sampler():
    install(solve_on_cpu)


if __name__ == "__main__":
    run(prepare_sampler)
