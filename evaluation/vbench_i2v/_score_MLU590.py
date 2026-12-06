"""Run the VBench I2V judges in the MLU590 image."""

import os
import sys

import packaging
import packaging.version
import pkg_resources

from ._score import main

if __name__ == "__main__":
    pkg_resources.packaging = packaging
    sys.modules["transformer_engine"] = None
    if os.environ.get("TIANYI_VBENCH_I2V_CPU") == "1":
        main("cpu")
    else:
        import torch
        import torch_mlu  # noqa: F401

        torch.mlu.set_device(0)
        torch.set_float32_matmul_precision("highest")
        torch.backends.mlu.matmul.allow_tf32 = False
        torch.backends.cnnl.allow_tf32 = True
        main("mlu:0")
