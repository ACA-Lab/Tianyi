"""Generate and score six views of 100 GSO objects on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/zero123plus_v11/gso100"
    )
    output = parser.parse_args().output_dir.resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_muxic500.sh"
    subprocess.run(
        [launcher, "--cpu", "-m", "evaluation.gso_zero123plus.prepare"],
        env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/lucidfusion/deps"},
        check=True,
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/zero123plus_v11/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            launcher,
            "--cpu",
            "-m",
            "evaluation.gso_zero123plus.score",
            "--device",
            "cpu",
        ],
        env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/clean-fid"},
        check=True,
    )


if __name__ == "__main__":
    main()
