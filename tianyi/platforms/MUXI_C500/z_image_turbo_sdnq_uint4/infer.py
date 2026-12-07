"""Generate with Z-Image-Turbo SDNQ on MetaX C500."""

import os
from runpy import run_module

if __name__ == "__main__":
    os.environ["SDNQ_USE_TORCH_COMPILE"] = "0"
    os.environ["SDNQ_USE_TRITON_MM"] = "0"
    os.environ["SDNQ_USE_OPENVINO_MM"] = "0"
    run_module("tianyi.models.z_image_turbo_sdnq_uint4.infer", run_name="__main__")
