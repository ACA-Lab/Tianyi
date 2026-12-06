"""Evaluate a MUXI C500 model on the fixed 50-image ImgEdit subset."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["whitebox_cartoonizer"], required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--benchmark-archive", help="Container path to Benchmark.tar")
    parser.add_argument("--judge-dir", help="Container path to the pinned Judge")
    parser.add_argument(
        "--phase", choices=["all", "prepare", "generate", "score"], default="all"
    )
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "imgedit50_muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    runner = ROOT / "scripts/run_muxic500.sh"
    launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"

    if args.phase in {"all", "prepare"}:
        benchmark = [runner, "--cpu", "-m", "evaluation.imgedit._benchmark", "50"]
        if args.benchmark_archive:
            benchmark.extend(["--archive", args.benchmark_archive])
        subprocess.run(benchmark, env=env, check=True)
    if args.phase in {"all", "generate"}:
        subprocess.run(
            [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
        )
    if args.phase in {"all", "score"}:
        judge = [runner, "-m", "evaluation.imgedit._judge", "--device-map", "cuda:0"]
        if args.judge_dir:
            judge.extend(["--model-dir", args.judge_dir])
        subprocess.run(judge, env=env, check=True)


if __name__ == "__main__":
    main()
