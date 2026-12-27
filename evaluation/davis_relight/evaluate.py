"""Generate and score the five DAVIS directional relighting clips."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(*, ascend=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["ltx23_relight"], required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/ltx23_relight/davis_relight"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    for profile, stage in (
        ("a100-cu124-davis-restoration", "generate"),
        ("a100-cu124", "score"),
    ):
        if ascend:
            env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/ComfyUI:/opt/comfy:/opt/wan"
            launch = ["bash", ROOT / "scripts/run_ascend910b.sh"]
        else:
            launch = [ROOT / "scripts/run_a100.sh", profile, "python3"]
        command = [
            *launch,
            "-m",
            f"evaluation.davis_relight.{stage}",
            "--output-dir",
            "/outputs",
        ]
        if ascend and stage == "generate":
            command.append("--ascend")
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
