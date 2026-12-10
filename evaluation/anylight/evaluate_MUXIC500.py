"""Evaluate AnyLight on the 50 HY3D-Bench relighting pairs on C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["anylight"], default="anylight")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/anylight/anylight50_muxic500")
    )
    parser.add_argument(
        "--phase", choices=["all", "prepare", "generate", "score"], default="all"
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    runner = ROOT / "scripts/run_muxic500.sh"
    if args.phase in ("all", "prepare"):
        env["TIANYI_MUXI_PYTHONPATH"] = (
            "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/qwen-edit"
        )
        subprocess.run(
            [
                runner,
                "-m",
                "evaluation.anylight._benchmark",
                "50",
                "--blender",
                "/opt/tianyi/anylight/bin/blender",
            ],
            env=env,
            check=True,
        )
    if args.phase in ("all", "generate"):
        launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
        subprocess.run(
            [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
        )
    if args.phase in ("all", "score"):
        env["TIANYI_MUXI_PYTHONPATH"] = (
            "/opt/tianyi/imgedit-judge:/opt/tianyi/qwen-edit"
        )
        subprocess.run(
            [
                runner,
                "-m",
                "evaluation.imgedit._judge",
                "--device-map",
                "auto",
                "--sdpa",
            ],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
