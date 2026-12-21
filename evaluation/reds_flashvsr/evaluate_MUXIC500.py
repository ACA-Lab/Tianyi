"""Run FlashVSR Tiny and score REDS validation sequence 027 on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FLASHVSR = "/opt/tianyi/flashvsr"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=("flashvsr_tiny", "flashvsr_v11_tiny")
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "reds_muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    launcher = ROOT / "scripts/run_muxic500.sh"
    subprocess.run(
        [
            launcher,
            "-m",
            "evaluation.reds_flashvsr.generate",
            "--model",
            args.model,
        ],
        env={
            **env,
            "TIANYI_MUXI_PYTHONPATH": (
                f"{FLASHVSR}:{FLASHVSR}/examples/WanVSR:{FLASHVSR}/deps"
            ),
        },
        check=True,
    )
    config = json.loads(
        (ROOT / "tianyi/models" / args.model / "config.json").read_text()
    )
    command = [launcher, "--cpu", "-m", "evaluation.reds_flashvsr.score"]
    if config["bicubic_baseline"]:
        command.append("--bicubic")
    subprocess.run(
        command,
        env={
            **env,
            "TIANYI_MUXI_PYTHONPATH": f"{FLASHVSR}/deps:/opt/tianyi/clean-fid",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
