"""Restore spatially blurred 33-frame clips with LTX-2.3 IC-LoRA Deblur."""

import argparse
import json
from pathlib import Path

from tianyi.models.comfy_video import run_png_guided_workflow

MODEL = Path(__file__).parent


def deblur(requests, prepare_server=None):
    run_png_guided_workflow(MODEL, requests, "deblurred", prepare_server)


def main(prepare_server=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--guides", type=Path)
    source.add_argument("--requests", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=1106)
    parser.add_argument("--output", type=Path, default=Path("/outputs/deblurred.mp4"))
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.prompt is None:
            parser.error("--guides requires --prompt")
        requests = [vars(args)]
    deblur(requests, prepare_server)


if __name__ == "__main__":
    main()
