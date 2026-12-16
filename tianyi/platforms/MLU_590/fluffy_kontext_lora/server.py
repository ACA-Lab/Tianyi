"""Run the Fluffy workflow with the eager Comfy Kitchen FP8 operators."""

import os
import runpy
import sys
from pathlib import Path
from types import ModuleType

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.argv.append("--disable-all-custom-nodes")
    backend = "comfy_kitchen.backends.triton"
    sys.modules[backend] = ModuleType(backend)
    set_precision(convolution_tf32=False)
    runpy.run_path(
        str(Path(os.environ["TIANYI_COMFY_ROOT"]) / "main.py"), run_name="__main__"
    )
