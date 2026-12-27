"""Recover multi-view geometry with HunyuanWorld-Mirror on Ascend 910B."""

from tianyi.models.hunyuanworld_mirror import infer
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model():
    use_fp32()
    return infer.load_model(device="npu")


if __name__ == "__main__":
    use_fp32()
    infer.main(device="npu")
