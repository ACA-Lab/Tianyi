"""Restore TorchVision 0.15 resize defaults for archived evaluation protocols."""

import sys

from torchvision import transforms
from torchvision.transforms import functional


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
