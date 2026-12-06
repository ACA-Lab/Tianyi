"""Generate TRELLIS text meshes on one MLU590."""

import argparse
import json
from pathlib import Path

from tianyi.models.trellis_text import generate, load_pipeline
from tianyi.models.video_diffusion import parse_video_requests
from tianyi.platforms.MLU_590.precision import set_precision


def main(model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=8)
    args, requests = parse_video_requests(parser)
    models = Path(__file__).resolve().parents[2] / "models"
    config = json.loads((models / model / "config.json").read_text())
    set_precision()
    pipe = load_pipeline(config, device="mlu:0")
    for request in requests:
        generate(
            pipe,
            request["prompt"],
            request["seed"],
            Path(request["output"]),
            args.steps,
        )
