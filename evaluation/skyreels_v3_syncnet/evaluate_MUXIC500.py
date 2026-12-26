"""Evaluate SkyReels V3 A2V on the 15 short LibriSpeech clips."""

import argparse
from pathlib import Path

from evaluation.wan_s2v_syncnet.evaluate_MUXIC500 import evaluate_avatar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/skyreels_v3_a2v-muxic500")
    )
    evaluate_avatar(
        parser.parse_args().output_dir,
        "skyreels_v3_a2v",
        "evaluation/skyreels_v3_syncnet/fixtures.json",
    )


if __name__ == "__main__":
    main()
