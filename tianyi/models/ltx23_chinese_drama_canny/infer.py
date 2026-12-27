"""Generate an 89-frame Chinese drama clip from a Canny guide sequence."""

import argparse
from pathlib import Path

from tianyi.models.comfy_video import run_png_guided_workflow

MODEL = Path(__file__).resolve().parent


def parse_request():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guides", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    return vars(parser.parse_args())


def main():
    run_png_guided_workflow(MODEL, [parse_request()], "chinese-drama")


if __name__ == "__main__":
    main()
