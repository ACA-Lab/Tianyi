"""Score the speech-conditioned portrait clips with native MLU SyncNet."""

import argparse
import os
from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from evaluation.wan_s2v_syncnet._score import FIXTURES, main, mux

SYNCNET = Path("/opt/tianyi/longcat-avatar/syncnet")
MUX_BIN = Path("/opt/tianyi/ffmpeg71/bin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--muxed-audio", action="store_true")
    args = parser.parse_args()
    os.environ["PATH"] = f"/opt/tianyi/ffmpeg42/bin:{os.environ['PATH']}"
    torch.mlu.set_device(0)
    main(
        Path("/outputs"),
        fixtures=args.fixtures,
        muxed_audio=args.muxed_audio,
        syncnet=SYNCNET,
        device="mlu:0",
        mux_video=partial(mux, ffmpeg=MUX_BIN / "ffmpeg", ffprobe=MUX_BIN / "ffprobe"),
        require_all_tracks=True,
    )
