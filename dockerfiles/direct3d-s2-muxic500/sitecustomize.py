"""Use the local DINOv2 source and native MACA attention in Direct3D-S2."""

import os

os.environ["TIANYI_DINOV2_SOURCE"] = "/opt/tianyi/manifold/dinov2"
os.environ["XFORMERS_DISABLED"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
