"""Evaluate 100 unconditional digit samples with a train-split MNIST feature network."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(*, ascend=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ddpm_mnist"))
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use two samples, the minimum for unbiased MMD.",
    )
    args = parser.parse_args()
    count = 2 if args.smoke else 100
    directory = args.output_dir / ("kid-smoke" if args.smoke else "kid100")
    models = "tianyi/models"
    runner = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu124-py310",
        "env",
        "CUBLAS_WORKSPACE_CONFIG=:4096:8",
        "python",
    ]
    classifier = []
    if ascend:
        weights = args.output_dir / "kid100/classifier.pt"
        if not weights.is_file():
            parser.error(f"Copy the A100 classifier to {weights} before scoring")
        classifier = ["--classifier", "/outputs/kid100/classifier.pt"]
        models = "tianyi/platforms/Ascend_910B"
        directory = directory.with_name(directory.name + "-ascend910b")
        runner = ["bash", ROOT / "scripts/run_ascend910b.sh"]
    directory.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(directory.resolve())}
    subprocess.run(
        [
            ROOT / models / "ddpm_mnist/run.sh",
            "--seed",
            "42",
            "--count",
            str(count),
            "--output-dir",
            "/outputs/images",
        ],
        env=env,
        check=True,
    )
    target = "/outputs"
    if ascend:
        env["TIANYI_OUTPUT_DIR"] = str(args.output_dir.resolve())
        target = f"/outputs/{directory.name}"
    subprocess.run(
        [
            *runner,
            "-m",
            "evaluation.mnist_kid.score",
            "--device",
            "npu" if ascend else "cuda",
            *classifier,
            "--images",
            f"{target}/images",
            "--count",
            str(count),
            "--output-dir",
            target,
        ],
        env=env,
        check=True,
    )
    metrics = json.loads((directory / "metrics.json").read_text())
    print(
        f"MNIST feature KID ({count} images): {metrics['kid_mean']:.8f} · {directory}"
    )


if __name__ == "__main__":
    main()
