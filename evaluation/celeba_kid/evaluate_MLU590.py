"""Generate CelebA samples on MLU590 and score them with Clean-FID."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("scoresdeve_ema_celeba64",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    model = Path("tianyi/platforms/MLU_590") / args.model
    config = Path("tianyi/models") / args.model / "config.json"
    output = args.output_dir or Path("outputs") / args.model / "celeba_kid_mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            ROOT / model / "run.sh",
            "--count",
            "100",
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--clean-fid-cpu",
            "-m",
            "evaluation.celeba_kid._score",
            config,
            "--cpu",
        ],
        env={**env, "TIANYI_CLEAN_FID_THREADS": ""},
        check=True,
    )


if __name__ == "__main__":
    main()
