"""Predict metric depth with DA3NESTED-GIANT-LARGE-1.1 on MLU590."""

from pathlib import Path

from tianyi.models.da3_nested_giant_large.infer import predict
from tianyi.models.depth_anything3 import load, main
from tianyi.platforms.MLU_590.precision import set_precision


def load_model():
    set_precision()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/da3_nested_giant_large/config.json"
    )
    return load(config, device="mlu:0")


if __name__ == "__main__":
    main(load_model, predict)
