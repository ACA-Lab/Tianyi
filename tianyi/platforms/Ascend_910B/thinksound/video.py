"""Decode the video streams used by MetaCLIP and Synchformer."""

import imageio_ffmpeg
import numpy as np
import torch


def frames(path, rate, limit):
    reader = imageio_ffmpeg.read_frames(
        str(path),
        pix_fmt="rgb24",
        input_params=["-threads", "2"],
        output_params=[
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-vf",
            f"fps={rate}",
            "-frames:v",
            str(limit),
            "-threads",
            "2",
        ],
    )
    try:
        width, height = next(reader)["size"]
        pixels = np.frombuffer(b"".join(reader), dtype=np.uint8)
    finally:
        reader.close()

    if not pixels.size:
        raise ValueError(f"No frames in {path}")
    frames = pixels.reshape(-1, height, width, 3).copy()
    return torch.from_numpy(frames).permute(0, 3, 1, 2)
