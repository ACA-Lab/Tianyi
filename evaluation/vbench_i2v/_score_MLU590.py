"""Score videos with the official VBench I2V judges on MLU590."""

import sys

import packaging
import packaging.version
import pkg_resources
import torch
import torch_mlu  # noqa: F401

from ._score import main

if __name__ == "__main__":
    pkg_resources.packaging = packaging
    sys.modules["transformer_engine"] = None
    torch.mlu.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    main("mlu:0")
