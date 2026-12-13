"""Start ComfyUI with eager Comfy Kitchen kernels on MLU590."""

import runpy
import sys

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.scail_attention import load_eager_kitchen

if __name__ == "__main__":
    set_precision()
    load_eager_kitchen()
    sys.argv[0] = str(COMFY / "main.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
