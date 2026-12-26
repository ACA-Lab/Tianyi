"""Generate the scored DAVIS relighting outputs in one ComfyUI process."""

import argparse
import json
from pathlib import Path

from evaluation.davis_relight.data import prepare_cases
from tianyi.models.ltx_video_edit import edit_videos


def generate(output, *, server_args=None, cases=None):
    if cases is None:
        cases = prepare_cases(output)
    edit_videos(
        Path(__file__).resolve().parents[2] / "tianyi/models/ltx23_relight",
        cases,
        server_args=server_args,
    )
    rows = [
        {key: case[key] for key in ("sequence", "direction", "seed", "prompt")}
        for case in cases
    ]
    (output / "cases.json").write_text(json.dumps(rows, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output = parser.parse_args().output_dir
    generate(output)


if __name__ == "__main__":
    main()
