"""Edit a video with TemporalNetXL and Canny guidance on MetaX C500."""

import argparse
import json
from pathlib import Path

from tianyi.models.temporalnet_xl import infer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--requests", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--initial-image", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.prompt is None or args.output is None:
            parser.error("--video requires --prompt and --output")
        requests = [vars(args)]

    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    for control in config["controlnets"]:
        control["pretrained_model_name_or_path"] = control.pop("repo_id")
    pipe = infer.load_pipeline(config)
    for request in requests:
        infer.edit_video(
            pipe,
            config,
            Path(request["video"]),
            request["prompt"],
            request["seed"],
            Path(request["output"]),
            request.get("frame_limit"),
            request.get("initial_image"),
        )


if __name__ == "__main__":
    main()
