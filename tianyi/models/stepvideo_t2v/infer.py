"""Generate a video with native StepVideo T2V."""

from pathlib import Path

from tianyi.models.stepvideo_runner import run_requests
from tianyi.models.video_diffusion import read_requests

CONFIG = Path(__file__).with_name("config.json")


if __name__ == "__main__":
    run_requests(
        read_requests(__doc__),
        CONFIG,
        "/opt/tianyi/stepvideo-t2v/api/call_remote_server.py",
        "tianyi.models.stepvideo_t2v._worker",
    )
