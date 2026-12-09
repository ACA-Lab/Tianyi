"""Score the full JoyHallo author example on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.joyhallo_syncnet.evaluate import prepare

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("joyhallo_v1",), default="joyhallo_v1")
    parser.add_argument(
        "--output-dir", type=Path, help="Defaults to outputs/<model>/muxic500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = (args.output_dir or ROOT / "outputs" / args.model / "muxic500").resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        prepare(output)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/joyhallo_v1/run.sh",
                "--image",
                "/outputs/1.jpg",
                "--audio",
                "/outputs/0.wav",
                "--output",
                "/outputs/generated.mp4",
            ],
            check=True,
            env=env,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/latentsync:/opt/tianyi/latentsync/deps:/opt/tianyi/transformers-4.51:"
        "/opt/tianyi/vace-preview:/opt/tianyi/gigatime/deps:/opt/tianyi/da3:/opt/tianyi/stream-diffvsr/deps"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.joyhallo_syncnet.evaluate",
            "--score-only",
            "/outputs",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
