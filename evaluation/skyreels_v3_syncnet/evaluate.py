"""Score 15 short LibriSpeech audio-conditioned SkyReels V3 clips."""

import argparse
from pathlib import Path

from evaluation.wan_s2v_syncnet.evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/skyreels_v3_a2v")
    )
    evaluate(
        parser.parse_args().output_dir,
        "skyreels_v3_a2v",
        fixtures="evaluation/skyreels_v3_syncnet/fixtures.json",
        muxed_audio=True,
    )


if __name__ == "__main__":
    main()
