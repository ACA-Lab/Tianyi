"""Generate the scored DAVIS relighting outputs in one ComfyUI process."""

import argparse
import json
from pathlib import Path

from evaluation.davis_relight.data import prepare_cases
from tianyi.models.ltx_video_edit import edit_videos


def generate(output, *, server_args=None, cases=None, ascend=False):
    if ascend:
        from imageio_ffmpeg import get_ffmpeg_exe

        from tianyi.platforms.Ascend_910B.ltx23_relight.infer import relight

        cases = prepare_cases(output, ffmpeg=get_ffmpeg_exe())
        relight(cases)
    else:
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
    parser.add_argument("--ascend", action="store_true")
    args = parser.parse_args()
    generate(args.output_dir, ascend=args.ascend)


if __name__ == "__main__":
    main()
