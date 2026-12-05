"""Animate a reference image with native StepVideo TI2V."""

from pathlib import Path

from tianyi.models.stepvideo_runner import run_requests
from tianyi.models.video_diffusion import read_requests

CONFIG = Path(__file__).with_name("config.json")


if __name__ == "__main__":
    run_requests(
        read_requests(__doc__, image_conditioned=True),
        CONFIG,
        "/opt/tianyi/stepvideo-ti2v/api/call_remote_server.py",
        "tianyi.models.stepvideo_ti2v._worker",
    )
