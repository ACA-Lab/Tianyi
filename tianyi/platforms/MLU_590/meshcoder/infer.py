"""Generate MeshCoder Blender instructions on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    sys.modules["transformer_engine"] = None

    from tianyi.models.meshcoder.infer import main as generate

    set_precision()
    generate(device="mlu:0")


if __name__ == "__main__":
    main()
