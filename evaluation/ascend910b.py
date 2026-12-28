"""Run a benchmark with the Ascend 910B model implementations."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def evaluate(benchmark, models, output_name, *, python_paths=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=models)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / f"{output_name}-ascend910b"
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if python_paths and args.model in python_paths:
        env["TIANYI_ASCEND_PYTHONPATH"] = python_paths[args.model]
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-c",
            (
                f"from evaluation.{benchmark}.score import main; "
                "main(model_package='tianyi.platforms.Ascend_910B')"
            ),
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


def evaluate_kid(model, benchmark, *, python_path=None, device=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / model / f"{benchmark}-ascend910b"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/Ascend_910B" / model / "run.sh",
                "--seed",
                "42",
                "--count",
                "100",
                "--output-dir",
                "/outputs/generated",
            ],
            check=True,
            env=env,
        )
    command = [
        "bash",
        ROOT / "scripts/run_ascend910b.sh",
        "-m",
        f"evaluation.{benchmark}.score",
    ]
    if python_path:
        env["TIANYI_ASCEND_PYTHONPATH"] = python_path
    if device:
        command.extend(["--device", device])
    subprocess.run(command, check=True, env=env)


def evaluate_directory(benchmark, python_path, *command):
    parser = argparse.ArgumentParser(
        description=f"Evaluate {benchmark} on Ascend 910B."
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / benchmark)
    args = parser.parse_args()
    run_directory(args.output_dir, python_path, *command)


def run_directory(output_dir, python_path, *command):
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            *command,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output_dir.resolve()),
            "TIANYI_ASCEND_PYTHONPATH": python_path,
        },
        check=True,
    )
