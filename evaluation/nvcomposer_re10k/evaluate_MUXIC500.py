"""Evaluate NVComposer on the RealEstate10K scene used for A100."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["nvcomposer"], default="nvcomposer")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/nvcomposer/re10k-muxic500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/av-17.1",
        "TIANYI_MUXI_OMP_NUM_THREADS": "8",
    }
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    cpu = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
        "evaluation.nvcomposer_re10k._score_MUXIC500",
    ]
    subprocess.run([*cpu, "--prepare"], env=env, check=True)
    if not args.score_only:
        launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
        subprocess.run(
            [
                launcher,
                "--images",
                *(
                    f"/outputs/inputs/{index}.jpg"
                    for index in protocol["context_indices"]
                ),
                "--output",
                "/outputs/generated.mp4",
                "--seed",
                str(protocol["seed"]),
                "--steps",
                str(protocol["steps"]),
                "--angle-x",
                str(protocol["angle_x"]),
                "--angle-y",
                str(protocol["angle_y"]),
                "--radius",
                str(protocol["radius"]),
            ],
            env=env,
            check=True,
        )
    subprocess.run(cpu, env=env, check=True)


if __name__ == "__main__":
    main()
