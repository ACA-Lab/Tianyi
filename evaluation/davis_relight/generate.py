"""Generate the scored DAVIS relighting outputs in one ComfyUI process."""

import argparse
import json
from pathlib import Path

from evaluation.davis_relight.data import prepare_cases
from tianyi.models.comfy_video import comfy_server
from tianyi.models.ltx_video_edit import edit_videos


def main(*, server=comfy_server):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output = parser.parse_args().output_dir
    cases = prepare_cases(output)
    edit_videos(
        Path(__file__).resolve().parents[2] / "tianyi/models/ltx23_relight",
        cases,
        server=server,
    )
    rows = [
        {key: case[key] for key in ("sequence", "direction", "seed", "prompt")}
        for case in cases
    ]
    (output / "cases.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
