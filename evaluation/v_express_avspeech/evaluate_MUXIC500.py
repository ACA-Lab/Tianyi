"""Evaluate V-Express on the 15 paired AVSpeech clips with one C500."""

import argparse
import os
import subprocess
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["v_express"], default="v_express")
    parser.add_argument(
        "--output-dir", type=Path, default=root / "outputs/v_express_avspeech"
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--use-prepared", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        from evaluation.v_express_avspeech.evaluate import prepare, write_requests

        if not args.use_prepared:
            prepare(output)
        write_requests(output, args.use_prepared)
        return

    env = dict(os.environ, TIANYI_OUTPUT_DIR=str(output))
    cpu = [root / "scripts/run_muxic500.sh", "--cpu", "-m"]
    cpu_env = dict(
        env, TIANYI_MUXI_PYTHONPATH="/opt/tianyi/v-express/deps:/opt/tianyi/insightface"
    )
    prepare_cmd = [
        *cpu,
        "evaluation.v_express_avspeech.evaluate_MUXIC500",
        "--prepare-only",
        "--output-dir",
        "/outputs",
    ]
    if args.use_prepared:
        prepare_cmd.append("--use-prepared")
    subprocess.run(prepare_cmd, env=cpu_env, check=True)
    launcher = root / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [*cpu, "evaluation.v_express_avspeech.score"], env=cpu_env, check=True
    )


if __name__ == "__main__":
    main()
