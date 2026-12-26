"""Generate and score one sample in each of 100 ImageNet classes."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(*, ascend=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    folder = "imagenet_class_fid_ascend910b" if ascend else "imagenet_class_fid"
    output = (args.output_dir or ROOT / "outputs" / args.model / folder).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    model_dir = ROOT / "tianyi/models" / args.model
    config = model_dir / "config.json"
    options = json.loads(config.read_text()) if config.is_file() else {}
    batch_size = options.get("imagenet_class_fid", {}).get("batch_size", 32)
    labels = [str(n) for n in range(0, 1000, 10)]
    if ascend:
        model_dir = ROOT / "tianyi/platforms/Ascend_910B" / args.model
    subprocess.run(
        [
            "bash",
            model_dir / "run.sh",
            "--class-labels",
            *labels,
            "--seed",
            "42",
            "--output-dir",
            "/outputs/generated",
        ],
        check=True,
        env=env,
    )
    if ascend:
        env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/parquet19"
        reference = scorer = ["bash", ROOT / "scripts/run_ascend910b.sh"]
    else:
        launcher = ROOT / "scripts/run_a100.sh"
        reference = [launcher, "a100-cu124-parquet19", "python"]
        scorer = [
            launcher,
            "a100-cu117-eval",
            "env",
            "CUDA_VISIBLE_DEVICES=",
            "OMP_NUM_THREADS=4",
            "OPENBLAS_NUM_THREADS=4",
            "/opt/vbench/bin/python",
        ]
    subprocess.run(
        [*reference, "-m", "evaluation.imagenet_class_fid.reference"],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            *scorer,
            "-m",
            "evaluation.imagenet_class_fid.score",
            "--batch-size",
            str(batch_size),
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
