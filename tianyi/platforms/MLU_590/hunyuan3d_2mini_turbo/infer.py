"""Reconstruct a mesh with Hunyuan3D-2mini Turbo on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision


def reconstruct(images, output):
    sys.modules["deepspeed"] = None
    from tianyi.models.hunyuan3d_2mini_turbo.infer import reconstruct as generate

    set_precision()
    generate(images, output)


if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    from tianyi.models.hunyuan3d_2mini_turbo.infer import main

    set_precision()
    main()
