"""Decode the two RGB frame streams used by ThinkSound feature extraction."""

import json
import os
import subprocess
from pathlib import Path

import torch

FFMPEG = Path("/opt/maca/ffmpeg/bin")


def read_video(source, streams):
    libraries = "/opt/maca/ffmpeg/lib:/opt/maca/ffmpeg/thirdparty/lib"
    env = os.environ | {
        "LD_LIBRARY_PATH": f"{libraries}:{os.environ['LD_LIBRARY_PATH']}"
    }
    probe = subprocess.check_output(
        [
            FFMPEG / "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            source,
        ],
        env=env,
    )
    dimensions = json.loads(probe)["streams"][0]
    width, height = dimensions["width"], dimensions["height"]
    clips = []
    for frame_rate, count in streams:
        raw = subprocess.check_output(
            [
                FFMPEG / "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                source,
                "-an",
                "-vf",
                f"fps={frame_rate}",
                "-frames:v",
                str(count),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ],
            env=env,
        )
        frames = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        clips.append(
            frames.reshape(-1, height, width, 3).permute(0, 3, 1, 2).contiguous()
        )
    return clips


def scale_rgb(frames):
    return frames.to(torch.float32).div(255)
