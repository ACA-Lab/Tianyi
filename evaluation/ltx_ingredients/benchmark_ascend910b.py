import os
import sys

from evaluation.ltx_ingredients.benchmark import main

if __name__ == "__main__":
    # The CPU scorer uses PyTorch 2.6, which cannot load the image's NPU extension.
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    sys.modules["torch_npu"] = None
    main()
