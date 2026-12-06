"""Score the nine X-Dance VBench dimensions on MLU590."""

import os
import sys

import packaging
import packaging.version
import pkg_resources
import torch
import torch_mlu  # noqa: F401
from torchvision import transforms
from torchvision.transforms import functional

from .protocol import score


def use_archived_resize():
    sys.path.insert(0, "/opt/tianyi/torchvision015")
    from torchvision015.transforms import functional as legacy

    mode = functional.InterpolationMode
    native_resize = transforms.Resize

    def resize(
        image, size, interpolation=mode.BILINEAR, max_size=None, antialias="warn"
    ):
        if isinstance(interpolation, mode):
            interpolation = legacy.InterpolationMode(interpolation.value)
        return legacy.resize(image, size, interpolation, max_size, antialias)

    class Resize(native_resize):
        def __init__(
            self, size, interpolation=mode.BILINEAR, max_size=None, antialias="warn"
        ):
            super().__init__(size, interpolation, max_size, antialias)

    functional.resize = resize
    transforms.Resize = transforms.transforms.Resize = Resize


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
