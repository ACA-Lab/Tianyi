"""Estimate point maps for two RGB views with Align3R and Depth Pro on MLU590."""

import torch_mlu  # noqa: F401

from tianyi.models.align3r_depthpro.infer import infer_scene as predict
from tianyi.models.align3r_depthpro.infer import main


def infer_scene(paths):
    return predict(paths, device="mlu:0")


if __name__ == "__main__":
    main(infer_scene)
