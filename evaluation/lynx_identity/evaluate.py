"""Generate and score the frozen Lynx human-face subset of VBench I2V."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/lynx_identity")
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pair = os.environ.get("GPU_ID", "0,1")
    devices = pair.split(",")
    if len(devices) != 2 or len(set(devices)) != 2:
        parser.error("GPU_ID must contain two distinct A100 devices")
    first = devices[0]
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    helper = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [
            helper,
            "a100-cu117-vbench-cpu",
            "python",
            "-m",
            "evaluation.lynx_identity.prepare",
        ],
        env=env,
        check=True,
    )
    launcher = ROOT / "tianyi/models/lynx_full/run.sh"
    for split, devices in (("single", first), ("dual", pair)):
        subprocess.run(
            [
                launcher,
                "--requests",
                f"/outputs/{split}.jsonl",
            ],
            env={**env, "GPU_ID": devices},
            check=True,
        )
    subprocess.run(
        [
            helper,
            "a100-cu124-lynx",
            "python",
            "-m",
            "evaluation.lynx_identity.score",
        ],
        env={**env, "GPU_ID": first},
        check=True,
    )


if __name__ == "__main__":
    main()
