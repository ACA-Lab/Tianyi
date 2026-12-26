"""Use native MLU fused attention in the SCAIL Preview Wan blocks."""

import runpy
import sys

import torch_mlu  # noqa: F401

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.scail_attention import (
    install_attention,
    load_eager_kitchen,
)


def main():
    main_path = COMFY / "main.py"
    sys.argv[0] = str(main_path)
    sys.path.insert(0, str(COMFY))
    load_eager_kitchen()

    import comfy.options

    comfy.options.enable_args_parsing()
    from comfy.ldm.wan.model import SCAILWanModel

    install_attention(SCAILWanModel, lambda q, k, v, options: True)
    runpy.run_path(str(main_path), run_name="__main__")


if __name__ == "__main__":
    main()
