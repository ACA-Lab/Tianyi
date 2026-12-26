"""Estimate scene depth and cameras with MapAnything on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.mapanything import depth_maps as depth_maps
from tianyi.models.mapanything import infer_scene as infer_scene
from tianyi.models.mapanything import load, main

CONFIG = Path(__file__).resolve().parents[3] / "models/map_anything/config.json"


def load_model(config=CONFIG):
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    return load(config, device="mlu:0")


if __name__ == "__main__":
    main(load_model)
