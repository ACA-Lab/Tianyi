"""Remove illumination with StableDelight on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    sys.modules["xformers"] = None

    from tianyi.models.yoso_delight.infer import main as run
    from tianyi.platforms.MLU_590.yoso_delight.resize import install_antialiased_resize

    set_precision()
    install_antialiased_resize()
    run("mlu:0")


if __name__ == "__main__":
    main()
