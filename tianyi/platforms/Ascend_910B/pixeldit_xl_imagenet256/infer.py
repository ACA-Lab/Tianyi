"""Generate ImageNet classes with PixelDiT-XL on Ascend 910B."""

from functools import partial
from unittest.mock import patch

import torch
from PIL import Image
from pixdit_core import modules

from tianyi.models.imagenet_sampling import main
from tianyi.models.pixeldit_xl_imagenet256 import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.pixeldit import attention


def generate(*components, label, seed):
    with torch.autocast("npu", dtype=torch.bfloat16):
        return infer.generate(*components, label=label, seed=seed, device="npu")


if __name__ == "__main__":
    use_fp32()
    with patch.object(modules, "scaled_dot_product_attention", attention):
        main(
            partial(infer.load_model, device="npu"),
            generate,
            __doc__,
            save=Image.Image.save,
        )
