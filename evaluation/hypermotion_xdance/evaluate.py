"""Prepare the 15 HyperMotion X-Dance pairs and score subject consistency."""

import argparse
from pathlib import Path

from evaluation.xdance_video_control.pose_pairs import prepare


def check_video(path):
    from evaluation.vbench_i2v._score import decode_all_frames

    if decode_all_frames(path) != 32:
        raise ValueError(f"Expected 32 frames in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    if args.prepare_only:
        prepare(args.output_dir)
    else:
        from evaluation.xdance_video_control._score import score

        score(args.output_dir, check_video=check_video)


if __name__ == "__main__":
    main()
