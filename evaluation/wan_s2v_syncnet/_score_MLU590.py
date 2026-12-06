"""Score the speech-conditioned portrait clips with native MLU SyncNet."""

import os
from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from evaluation.wan_s2v_syncnet._score import main, mux

SYNCNET = Path("/opt/tianyi/longcat-avatar/syncnet")
MUX_BIN = Path("/opt/tianyi/ffmpeg71/bin")


if __name__ == "__main__":
    os.environ["PATH"] = f"/opt/tianyi/ffmpeg42/bin:{os.environ['PATH']}"
    torch.mlu.set_device(0)
    main(
        Path("/outputs"),
        syncnet=SYNCNET,
        device="mlu:0",
        mux_video=partial(mux, ffmpeg=MUX_BIN / "ffmpeg", ffprobe=MUX_BIN / "ffprobe"),
        require_all_tracks=True,
    )
