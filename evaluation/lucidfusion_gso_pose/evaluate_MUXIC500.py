"""Run LucidFusion's GSO-10 pose evaluation on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/lucidfusion/gso_pose"
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/lucidfusion/deps:/opt/tianyi/ati:/opt/tianyi/hairfastgan/deps"
        ),
    }
    cpu = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m"]
    subprocess.run(
        [*cpu, "evaluation.lucidfusion_gso_pose.prepare"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/lucidfusion/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*cpu, "evaluation.lucidfusion_gso_pose.score"], env=env, check=True)


if __name__ == "__main__":
    main()
