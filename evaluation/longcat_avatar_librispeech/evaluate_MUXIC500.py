"""Evaluate LongCat Avatar on the 15 short LibriSpeech clips."""

import argparse
from pathlib import Path

from evaluation.wan_s2v_syncnet.evaluate_MUXIC500 import evaluate_avatar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/longcat_avatar_mlx-muxic500")
    )
    evaluate_avatar(
        parser.parse_args().output_dir,
        "longcat_avatar_mlx",
        "evaluation/longcat_avatar_librispeech/fixtures.json",
    )


if __name__ == "__main__":
    main()
