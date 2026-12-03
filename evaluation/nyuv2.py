"""Read RGB and depth frames from the labeled NYU Depth V2 MAT file."""

import h5py
from huggingface_hub import hf_hub_download
from PIL import Image


def labeled_frames():
    path = hf_hub_download(
        "andrew-healey/nyuv2",
        "nyu_depth_v2_labeled.mat",
        revision="742f4d8a35f024263c6a9f7f316954b06ec5a817",
    )
    return h5py.File(path, "r")


def rgb_frame(dataset, index):
    return Image.fromarray(dataset["images"][index].transpose(2, 1, 0))
