"""Reconstruct a scene with VGG-T³ on Ascend 910B."""

from tianyi.models.vgg_ttt import infer
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model():
    use_fp32()
    return infer.load_model(device="npu")


if __name__ == "__main__":
    infer.main(load_model)
