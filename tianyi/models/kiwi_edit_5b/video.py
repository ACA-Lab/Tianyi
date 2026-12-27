"""Decode RGB frames and frame rate for Kiwi-Edit and its LOVEU evaluation."""

import torch
from torchvision import io


def decode_video(path):
    if hasattr(io, "read_video"):
        frames, _, info = io.read_video(str(path), pts_unit="sec")
        return frames, info["video_fps"]

    # TorchVision 0.24 removed the video reader.
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate)
        frames = [
            torch.from_numpy(frame.to_ndarray(format="rgb24"))
            for frame in container.decode(stream)
        ]
    if not frames:
        raise ValueError(f"No video frames in {path}")
    return torch.stack(frames), fps
