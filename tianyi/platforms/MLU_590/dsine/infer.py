"""Predict DSINE surface normals on MLU590."""

from tianyi.models.dsine import infer
from tianyi.platforms.MLU_590.precision import set_precision


def load_model():
    set_precision()
    return infer.load_model("mlu:0")


if __name__ == "__main__":
    infer.main(loader=load_model)
