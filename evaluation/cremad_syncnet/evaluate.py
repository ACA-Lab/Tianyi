"""Generate and score the 100 frozen CREMA-D test clips."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "bytedance": ("latentsync", "a100-cu124-latentsync"),
    "chunyu": ("latentsync_chunyu", "a100-cu124-latentsync-legacy"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=MODELS, default="bytedance")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    model, profile = MODELS[args.variant]
    output = (args.output_dir or ROOT / "outputs" / model / "cremad").resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launch = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [
            launch,
            "a100-cu124-py310-ffmpeg44-cpu",
            "python",
            "-m",
            "evaluation.cremad_syncnet.prepare",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "tianyi/models" / model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            launch,
            profile,
            "python3",
            "-m",
            "evaluation.cremad_syncnet.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
