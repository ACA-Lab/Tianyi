"""Render and score the 100 frozen RenderFormer scenes."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/renderformer"))
    parser.add_argument("--references-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    cpu = [launcher, "a100-cu124-renderformer-cpu", "python"]
    gpu = [launcher, "a100-cu124-renderformer"]
    subprocess.run(
        [*cpu, "-m", "evaluation.renderformer_hdr._prepare", "/outputs/prepared"],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            *gpu,
            "/opt/blender-4.0.2/blender",
            "-b",
            "--python-exit-code",
            "1",
            "--python",
            "/workspace/evaluation/renderformer_hdr/_reference.py",
            "--",
            "--prepared",
            "/outputs/prepared",
            "--output",
            "/outputs/reference",
        ],
        check=True,
        env=env,
    )
    if args.references_only:
        return
    scenes = [f"/outputs/prepared/{index:04d}.h5" for index in range(100)]
    subprocess.run(
        [
            ROOT / "tianyi/models/renderformer/run.sh",
            "--scene",
            *scenes,
            "--output-dir",
            "/outputs/predictions",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            *cpu,
            "-m",
            "evaluation.renderformer_hdr._score",
            "--references",
            "/outputs/reference",
            "--predictions",
            "/outputs/predictions",
            "--output",
            "/outputs/metrics",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
