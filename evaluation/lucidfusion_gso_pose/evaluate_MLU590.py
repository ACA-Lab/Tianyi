"""Run LucidFusion's GSO-10 pose evaluation on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "scripts/run_mlu590.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lucidfusion",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/lucidfusion/gso_pose"
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    cpu = [RUN, "--lucidfusion-cpu", "-m"]
    subprocess.run(
        [*cpu, "evaluation.lucidfusion_gso_pose.prepare"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590/lucidfusion/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*cpu, "evaluation.lucidfusion_gso_pose.score"], env=env, check=True)


if __name__ == "__main__":
    main()
