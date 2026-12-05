"""Score LongCat Avatar's muxed audio on the 15 LibriSpeech fixtures."""

import argparse
from pathlib import Path

from evaluation.wan_s2v_syncnet.evaluate import evaluate

FIXTURES = "/workspace/evaluation/longcat_avatar_librispeech/fixtures.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/longcat_avatar_librispeech")
    )
    evaluate(
        parser.parse_args().output_dir,
        "longcat_avatar_mlx",
        fixtures=FIXTURES,
        muxed_audio=True,
    )


if __name__ == "__main__":
    main()
