"""Run WindowSeat on Nature, Real20 and SIR2-500 using two MetaX C500 devices."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/windowseat_muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/windowseat:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.35:/opt/tianyi/peft-0.19:/opt/tianyi/transformers-4.57:/opt/tianyi/gigatime/deps",
    }
    cpu = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m"]
    if not args.score_only:
        subprocess.run([*cpu, "evaluation.windowseat.prepare"], check=True, env=env)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/windowseat/run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            check=True,
            env=env,
        )
    subprocess.run([*cpu, "evaluation.windowseat.score"], check=True, env=env)


if __name__ == "__main__":
    main()
