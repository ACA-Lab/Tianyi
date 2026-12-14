"""Reproduce the ImgEdit background masks on the C500 host CPU."""

import os
import runpy
import sys

if __name__ == "__main__":
    # Use the reference CPU instruction set for pixels near the mask threshold.
    os.environ["ATEN_CPU_CAPABILITY"] = "avx2"
    os.environ["ONEDNN_MAX_CPU_ISA"] = "AVX2"
    os.environ["MKL_ENABLE_INSTRUCTIONS"] = "AVX2"
    # Kornia imports this GPU extension even on a CPU-only PyTorch build.
    sys.modules["flash_attn"] = None
    runpy.run_module("tianyi.models.rmbg2_masks.prepare", run_name="__main__")
