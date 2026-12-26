"""Generate 100 Sonic clips and measure lip sync on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["sonic"])
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/sonic_hdtf-mlu590")
    )
    parser.add_argument("--use-prepared", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.prepare_only:
        from evaluation.sonic_hdtf.prepare import prepare

        output.mkdir(parents=True, exist_ok=True)
        prepare(output, args.use_prepared)
        return

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launch = ROOT / "scripts/run_mlu590.sh"
    for command in (
        [
            launch,
            "--sonic-prepare",
            "-m",
            "evaluation.sonic_hdtf.evaluate_MLU590",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
            "--prepare-only",
            *(["--use-prepared"] if args.use_prepared else []),
        ],
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        [launch, "--sonic-score", "-m", "evaluation.sonic_hdtf.score", "syncnet"],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
