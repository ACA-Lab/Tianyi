"""Generate and score the three Ref2Font V3 font atlases on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/ref2font_v3/muxic500"
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    cpu_env = {**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/clean-fid"}
    cpu = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
        "evaluation.ref2font_atlas.evaluate",
    ]
    subprocess.run([*cpu, "prepare", "--work-dir", "/outputs"], check=True, env=cpu_env)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/ref2font_v3/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        check=True,
        env=env,
    )
    subprocess.run([*cpu, "score", "--work-dir", "/outputs"], check=True, env=cpu_env)


if __name__ == "__main__":
    main()
