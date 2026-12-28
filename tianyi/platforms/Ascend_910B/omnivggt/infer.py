"""Estimate per-view depth from RGB images with OmniVGGT on Ascend 910B."""

import torch_npu  # noqa: F401

from tianyi.models.omnivggt import infer


def load_model():
    return infer.load_model(device="npu:0")


if __name__ == "__main__":
    infer.main(device="npu:0")
