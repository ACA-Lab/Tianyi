"""Restore a low-resolution image with DiffBIR v1 general on Ascend 910B."""

from tianyi.models.diffbir_v1_general import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

upscale = infer.upscale


def load_model():
    use_fp32()
    return infer.load_model(device="npu:0")


if __name__ == "__main__":
    infer.main(load=load_model)
