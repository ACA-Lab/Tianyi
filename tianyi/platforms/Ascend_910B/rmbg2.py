"""Reproduce the frozen ImgEdit masks with the reference CPU kernels."""

import os
import runpy
import sys

if __name__ == "__main__":
    # A different reduction order can flip pixels at the mask threshold.
    os.environ["ATEN_CPU_CAPABILITY"] = "avx2"
    os.environ["ONEDNN_MAX_CPU_ISA"] = "AVX2"
    os.environ["MKL_ENABLE_INSTRUCTIONS"] = "AVX2"
    # The NPU extension targets the inference stack's PyTorch version.
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    sys.modules["torch_npu"] = None
    runpy.run_module("tianyi.models.rmbg2_masks.prepare", run_name="__main__")
