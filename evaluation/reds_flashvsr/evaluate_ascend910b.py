"""Evaluate FlashVSR Tiny on REDS validation sequence 027 on one 910B."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=("flashvsr_tiny", "flashvsr_v11_tiny")
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "reds-ascend910b"
    ).resolve()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/flashvsr:/opt/tianyi/flashvsr/examples/WanVSR",
    }
    command = ["bash", ROOT / "scripts/run_ascend910b.sh"]
    subprocess.run(
        [
            *command,
            "-c",
            "from evaluation.reds_flashvsr.generate import main; "
            "main(model_package='tianyi.platforms.Ascend_910B')",
            "--model",
            args.model,
        ],
        env=env,
        check=True,
    )
    config = json.loads(
        (ROOT / "tianyi/models" / args.model / "config.json").read_text()
    )
    scoring = [*command, "-m", "evaluation.reds_flashvsr.score"]
    if config["bicubic_baseline"]:
        scoring.append("--bicubic")
    subprocess.run(scoring, env=env, check=True)


if __name__ == "__main__":
    main()
