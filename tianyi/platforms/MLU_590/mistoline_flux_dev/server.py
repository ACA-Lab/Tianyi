"""Start ComfyUI with BF16 FLUX weights and scaled FP8 T5 on MLU590."""

import runpy
import sys
from pathlib import Path

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    sys.modules["triton"] = None
    work = Path(sys.argv[sys.argv.index("--base-directory") + 1])
    sys.argv.extend(("--front-end-root", str(work / "web")))

    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.model_management as management

    management.should_use_bf16 = lambda *args, **kwargs: True
    management.supports_fp64 = lambda device=None: False
    runpy.run_path(str(COMFY / "main.py"), run_name="__main__")
