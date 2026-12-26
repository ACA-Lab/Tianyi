"""Score the nine X-Dance VBench dimensions on MLU590."""

import os
import sys

import packaging
import packaging.version
import pkg_resources
import torch
import torch_mlu  # noqa: F401

from tianyi.platforms.MLU_590.torchvision_resize import use_archived_resize

from .protocol import score

if __name__ == "__main__":
    pkg_resources.packaging = packaging
    sys.modules["transformer_engine"] = None
    os.environ["TIANYI_VBENCH_AMT_MEMORY_MIB"] = "40326.4"
    torch.mlu.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    use_archived_resize()
    score("mlu:0")
