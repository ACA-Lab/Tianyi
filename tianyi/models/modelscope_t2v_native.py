"""Run requests with the native ModelScope text-to-video pipeline."""

from pathlib import Path

import torch
from modelscope.pipelines import pipeline


def generate_videos(root, requests, *, configure=None):
    pipe = pipeline("text-to-video-synthesis", root)
    if configure is not None:
        configure(pipe)
    for row in requests:
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        # ModelScope samples the initial noise on CPU using PyTorch's default RNG.
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(row["seed"])
            pipe({"text": row["prompt"]}, output_video=str(output.resolve()))
