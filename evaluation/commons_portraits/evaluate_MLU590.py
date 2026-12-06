"""Run the 96 Commons portrait restoration cases on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


SPANDREL_MODELS = ("clearreality_v1", "ultrasharp", "ultrasharp_v2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("diffbir_v1_general", *SPANDREL_MODELS), required=True
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    base = args.output_dir or ROOT / "outputs" / args.model
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str((base / "commons-portraits-mlu590").resolve()),
    }
    launcher = ROOT / "scripts/run_mlu590.sh"
    if args.model in SPANDREL_MODELS:
        subprocess.run(
            [
                launcher,
                "--portrait-spandrel",
                "-c",
                "from evaluation.commons_portraits.score import main; "
                "main(model_package='tianyi.platforms.MLU_590')",
                "--model",
                args.model,
                "--output-dir",
                "/outputs",
            ],
            env=env,
            check=True,
        )
        return

    cpu = [
        launcher,
        "--cpu-image-metrics",
        "-m",
        "evaluation.commons_portraits._paired",
    ]
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run([*cpu, "prepare"], env=env, check=True)
    subprocess.run(
        [runner, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run([*cpu, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
