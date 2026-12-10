"""Start ComfyUI with the recorded Light Migration precision policy."""

import os
import runpy
from pathlib import Path

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision(convolution_tf32=False)
    runpy.run_path(
        str(Path(os.environ["TIANYI_COMFY_ROOT"]) / "main.py"), run_name="__main__"
    )
