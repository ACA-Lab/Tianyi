"""Predict metric depth with Depth Anything 3 Nested Giant-Large 1.1 on Ascend 910B."""

from pathlib import Path

from tianyi.models.da3_nested_giant_large.infer import predict
from tianyi.models.depth_anything3 import load, main
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model():
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/da3_nested_giant_large/config.json"
    )
    return load(config, device="npu")


if __name__ == "__main__":
    main(load_model, predict)
