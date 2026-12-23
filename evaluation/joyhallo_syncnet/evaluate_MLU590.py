"""Measure lip sync on JoyHallo's Mandarin example."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluate import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["joyhallo_v1"])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    host = Path(os.environ.get("TIANYI_OUTPUT_DIR", root / "outputs")) / args.model
    host.mkdir(parents=True, exist_ok=True)
    prepare(host)
    output = Path("/outputs") / args.model
    subprocess.run(
        [
            "bash",
            root / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--image",
            output / "1.jpg",
            "--audio",
            output / "0.wav",
            "--output",
            output / "generated.mp4",
        ],
        check=True,
    )
    subprocess.run(
        [
            "bash",
            root / "scripts/run_mlu590.sh",
            "--latentsync",
            "-m",
            "evaluation.joyhallo_syncnet.evaluate",
            "--score-only",
            output,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
