"""Animate a human or animal portrait with speech on MetaX C500."""

import argparse
import json
import os
from pathlib import Path

import torch

from tianyi.models.joyvasa import infer
from tianyi.models.video_diffusion import parse_video_requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    audio = parser.add_mutually_exclusive_group(required=True)
    audio.add_argument("--audio", type=Path)
    audio.add_argument("--author-audio", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--animation-mode", choices=("human", "animal"), default="human")
    mode.add_argument("--vbench-modes", action="store_true")
    args, requests = parse_video_requests(parser, image_only=True)

    os.environ["IMAGEIO_FFMPEG_EXE"] = "/usr/bin/ffmpeg"
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    speech = (
        infer.author_audio(config["author_audio"]) if args.author_audio else args.audio
    )
    assets = infer.load_assets(config)
    sampling = config["sampling"]
    active_mode = None
    pipeline = None
    for request in requests:
        animation = args.animation_mode
        if args.vbench_modes:
            fixture = Path(request["output"]).stem
            animation = "animal" if fixture in config["animal_fixtures"] else "human"
        if animation != active_mode:
            del pipeline
            pipeline = infer.load_pipeline(animation, assets, sampling)
            active_mode = animation

        # Seed after loading the renderer so the first clip uses the requested seed.
        torch.manual_seed(request["seed"])
        torch.cuda.manual_seed_all(request["seed"])
        infer.generate(pipeline, animation, request, speech, sampling)


if __name__ == "__main__":
    main()
