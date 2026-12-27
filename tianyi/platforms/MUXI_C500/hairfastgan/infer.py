"""Run HairFastGAN with native PyTorch operators on MetaX C500."""

from functools import wraps
from unittest.mock import patch

import torch
from torchvision import transforms

from tianyi.models.hairfastgan import infer


def antialias_by_default(resize, positional_count):
    @wraps(resize)
    def wrapped(*args, **kwargs):
        if len(args) < positional_count:
            kwargs.setdefault("antialias", True)
        return resize(*args, **kwargs)

    return wrapped


def main():
    # MACA's TorchVision uses the older default when antialias is omitted.
    with (
        patch.object(
            transforms.Resize,
            "__init__",
            antialias_by_default(transforms.Resize.__init__, 4),
        ),
        patch.object(
            transforms.functional,
            "resize",
            antialias_by_default(transforms.functional.resize, 5),
        ),
    ):
        from hair_swap import HairFast

        with patch.object(HairFast, "swap", torch.inference_mode()(HairFast.swap)):
            infer.main()


if __name__ == "__main__":
    main()
