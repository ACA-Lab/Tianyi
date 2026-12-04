"""Score OmniAvatar on 15 short LibriSpeech talking-portrait clips."""

import argparse
from pathlib import Path

from evaluation.wan_s2v_syncnet.evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/omniavatar_14b")
    )
    evaluate(
        parser.parse_args().output_dir,
        "omniavatar_14b",
        fixtures="evaluation/omniavatar_syncnet/fixtures.json",
        muxed_audio=True,
    )


if __name__ == "__main__":
    main()
