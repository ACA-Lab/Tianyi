"""Compute ChronoMagic-Bench CHScore for one or more video files."""

import argparse
import json
import math
from pathlib import Path

import torch
from chronomagic_author_score import get_score, process_video
from cotracker.predictor import CoTrackerPredictor
from huggingface_hub import hf_hub_download

MODEL = "BestWishYsh/ChronoMagic-Bench"
REVISION = "8ed0746ec6b8a54901e13d103a47ee3fcbcbed13"


def main(*, device="cuda", setup=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    checkpoint = hf_hub_download(MODEL, "CHScore/cotracker2.pth", revision=REVISION)
    torch.manual_seed(args.seed)
    tracker = CoTrackerPredictor(checkpoint=checkpoint).to(device).eval()
    if setup is not None:
        setup(tracker)
    scores = {}
    for path in args.videos:
        _, video = process_video(str(path), size=None)
        with torch.inference_mode():
            score = get_score(tracker, video.to(device), grid_size=30, threshold=0.1)
        if not all(math.isfinite(value) for value in score.values()):
            raise ValueError(f"Non-finite CHScore for {path}")
        scores[str(path)] = score

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
