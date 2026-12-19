"""Animate an image with four C500 tensor-parallel workers."""

import os

from tianyi.models.stepvideo_runner import run_requests
from tianyi.models.stepvideo_ti2v.infer import CONFIG
from tianyi.models.video_diffusion import read_requests

if __name__ == "__main__":
    os.environ.update(
        NCCL_SOCKET_IFNAME="lo",
        GLOO_SOCKET_IFNAME="lo",
        NO_PROXY="127.0.0.1,localhost",
        TORCH_NCCL_DUMP_ON_TIMEOUT="0",
    )
    run_requests(
        read_requests(__doc__, image_conditioned=True),
        CONFIG,
        "/opt/tianyi/stepvideo-ti2v/api/call_remote_server.py",
        "tianyi.models.stepvideo_ti2v._worker",
    )
