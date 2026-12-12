"""Read the same RGB streams as torio's basic video decoder."""

import json
import subprocess

import numpy as np
import torch


def decode(video, fps, count):
    probe = subprocess.check_output(
        [
            "/usr/local/ffmpeg/bin/ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            video,
        ],
        timeout=60,
    )
    stream = json.loads(probe)["streams"][0]
    frames = subprocess.check_output(
        [
            "/usr/local/ffmpeg/bin/ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            video,
            "-an",
            "-sn",
            "-dn",
            "-vf",
            f"fps={fps},format=pix_fmts=rgb24",
            "-frames:v",
            str(count),
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        timeout=180,
    )
    height, width = stream["height"], stream["width"]
    if len(frames) != count * height * width * 3:
        raise ValueError(f"{video} must contain at least nine seconds of video")
    pixels = (
        np.frombuffer(frames, dtype=np.uint8).reshape(count, height, width, 3).copy()
    )
    return torch.from_numpy(pixels).permute(0, 3, 1, 2).contiguous()
