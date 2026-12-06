"""Run HairFastGAN with native PyTorch operators on MetaX C500."""

from functools import wraps
from unittest.mock import patch

import torch
from torchvision import transforms

from tianyi.models.hairfastgan import infer

WEIGHT_FILES = [
    *infer.WEIGHT_FILES,
    "pretrained_models/FeatureStyleEncoder/143_enc.pth",
    "pretrained_models/FeatureStyleEncoder/79999_iter.pth",
    "pretrained_models/FeatureStyleEncoder/backbone.pth",
    "pretrained_models/FeatureStyleEncoder/psp_ffhq_encode.pt",
    "pretrained_models/sean_checkpoints/CelebA-HQ_pretrained/latest_net_G.pth",
]


def antialias_by_default(resize, positional_count):
    @wraps(resize)
    def wrapped(*args, **kwargs):
        if len(args) < positional_count:
            kwargs.setdefault("antialias", True)
        return resize(*args, **kwargs)

    return wrapped


def edited_image(swap):
    @wraps(swap)
    @torch.inference_mode()
    def wrapped(*args, **kwargs):
        image = swap(*args, **kwargs)
        return image[0] if isinstance(image, tuple) else image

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
        patch.object(infer, "WEIGHT_FILES", WEIGHT_FILES),
    ):
        from hair_swap import HairFast

        with patch.object(HairFast, "swap", edited_image(HairFast.swap)):
            infer.main()


if __name__ == "__main__":
    main()
