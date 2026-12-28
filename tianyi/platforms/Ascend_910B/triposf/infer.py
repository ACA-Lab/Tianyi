"""Reconstruct a mesh with TripoSF on Ascend 910B."""

from tianyi.models.triposf import infer
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model():
    use_fp32()
    return infer.load_model(device="npu:0")


if __name__ == "__main__":
    infer.main(model_loader=load_model)
