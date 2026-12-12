"""Generate a 33-frame LTX-2 clip from relative-depth guide images."""

import argparse
from pathlib import Path

from tianyi.models.comfy_video import run_png_guided_workflow

MODEL = Path(__file__).resolve().parent


def main(*, prepare_server=None, server_module=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guides", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_png_guided_workflow(
        MODEL,
        [vars(args)],
        "ltx2-depth",
        prepare_server=prepare_server,
        server_module=server_module,
    )


if __name__ == "__main__":
    main()
