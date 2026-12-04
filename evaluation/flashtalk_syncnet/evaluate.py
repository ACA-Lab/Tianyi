"""Run FlashTalk on the 15 frozen LibriSpeech windows and score their audio sync."""

import argparse
from pathlib import Path

from evaluation.wan_s2v_syncnet.evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/soulx_flashtalk")
    )
    evaluate(
        parser.parse_args().output_dir,
        "soulx_flashtalk",
        fixtures="evaluation/flashtalk_syncnet/fixtures.json",
        muxed_audio=True,
    )


if __name__ == "__main__":
    main()
