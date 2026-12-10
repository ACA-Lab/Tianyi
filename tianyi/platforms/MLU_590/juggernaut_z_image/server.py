"""Start the native Juggernaut workflow with its archived MLU math settings."""

import os
import runpy
import sys
from pathlib import Path

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    # The optional CUDA Triton backend falls back to eager operators on MLU.
    sys.modules["triton"] = None
    runpy.run_path(
        str(Path(os.environ["TIANYI_COMFY_ROOT"]) / "main.py"), run_name="__main__"
    )
