"""Evaluate Kolors IP-Adapter Plus on C500 using the author's reference portrait."""

import argparse
import json
from pathlib import Path
from urllib.request import urlretrieve

from evaluation.geneval.evaluate_MUXIC500 import evaluate

REFERENCE = "https://raw.githubusercontent.com/Kwai-Kolors/Kolors/038818d244ed103056abd10f429729a26af4d239/ipadapter/asset/test_ip.jpg"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/kolors_ip_adapter_plus/geneval553_muxic500"),
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    directory = args.output_dir.resolve()
    if not args.score_only:
        directory.mkdir(parents=True, exist_ok=True)
        urlretrieve(REFERENCE, directory / "test_ip.jpg")
    result = evaluate(
        "kolors_ip_adapter_plus",
        directory,
        count=553,
        fixed_reference="/outputs/test_ip.jpg",
        score_only=args.score_only,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
