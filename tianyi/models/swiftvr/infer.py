"""Restore a video or a folder of frames with SwiftVR."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download
from swiftvr import SwiftVRPipeline

CONFIG = Path(__file__).with_name("config.json")


def load_model(checkpoint, runtime, device="cuda"):
    weights = snapshot_download(
        **checkpoint,
        allow_patterns=[
            "reae.safetensors",
            "prompt_embedding.safetensors",
            "transformer/*",
        ],
    )
    return SwiftVRPipeline.from_pretrained(weights).to(device, **runtime)


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path)
    inputs.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path, default=Path("/outputs/restored.mp4"))
    parser.add_argument("--fps", type=float)
    parser.add_argument("--png", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    requests = (
        [json.loads(line) for line in args.requests.read_text().splitlines()]
        if args.requests
        else [
            {
                "input_path": args.input,
                "output_path": args.output,
                "fps": args.fps,
                "png_save": args.png,
            }
        ]
    )
    model = load_model(config["checkpoint"], config["runtime"], device)
    for request in requests:
        model.restore_video(**request, **config["restoration"])


if __name__ == "__main__":
    main()
