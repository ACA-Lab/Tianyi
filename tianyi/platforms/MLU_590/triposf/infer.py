"""Reconstruct a mesh with TripoSF on MLU590."""

from tianyi.models.triposf import infer
from tianyi.platforms.MLU_590.precision import set_precision


def load_model():
    set_precision()
    return infer.load_model(device="mlu:0")


if __name__ == "__main__":
    infer.main(model_loader=load_model)
