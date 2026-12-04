"""Generate 100 PhotoMaker V2 outputs and score face identity on CPU."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/photomaker_v2")
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    runner = ROOT / "tianyi/models/photomaker_v2/run.sh"
    subprocess.run(
        [
            launcher,
            "a100-cu124-py310-cpu",
            "python",
            "-m",
            "evaluation.coco_face_identity._dataset",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [runner, "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run(
        [
            launcher,
            "a100-cu124-liveportrait-score",
            "python",
            "-m",
            "evaluation.coco_face_identity._score",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
