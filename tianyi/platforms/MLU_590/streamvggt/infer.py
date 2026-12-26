"""Stream RGB views through StreamVGGT on MLU590."""

from tianyi.models.streamvggt.infer import load_model as load
from tianyi.models.streamvggt.infer import main, predict_depth
from tianyi.platforms.MLU_590.precision import set_precision

__all__ = ["load_model", "predict_depth"]


def load_model():
    set_precision()
    return load("mlu:0")


if __name__ == "__main__":
    set_precision()
    main("mlu:0")
