"""Generate CIFAR-10 samples on MLU590 and score them with Clean-FID."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=("ddpm_ema_cifar10", "r3gan_cifar10")
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    model = Path("tianyi/platforms/MLU_590") / args.model
    class_conditioned = args.model == "r3gan_cifar10"
    config_dir = model if class_conditioned else Path("tianyi/models") / args.model
    config = config_dir / "config.json"
    protocol = json.loads((ROOT / config).read_text())["evaluation"]
    output = args.output_dir or Path("outputs") / args.model / "cifar10_kid_mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    condition = (
        ["--class-index", str(protocol["class_index"])] if class_conditioned else []
    )
    subprocess.run(
        [
            ROOT / model / "run.sh",
            "--seed",
            "42",
            "--count",
            str(protocol.get("generated_count", 100)),
            *condition,
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    scorer = (
        ["evaluation.clean_fid._score_MLU590", config]
        if class_conditioned
        else ["evaluation.cifar10_kid._score", config, "--cpu"]
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--clean-fid" if class_conditioned else "--clean-fid-cpu",
            "-m",
            *scorer,
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
