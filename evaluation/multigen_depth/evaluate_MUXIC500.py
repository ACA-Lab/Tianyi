"""Evaluate ControlNet Union ProMax on the MultiGen depth subset using MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.multigen_depth.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/controlnet_union_promax_muxic500"),
    )
    output = parser.parse_args().output_dir.resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runner = ROOT / "scripts/run_muxic500.sh"
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.multigen_depth._dataset"],
        env=env,
        check=True,
    )
    # One process keeps the same random stream across all 50 batches.
    launcher = ROOT / "tianyi/platforms/MUXI_C500/controlnet_union_promax/run.sh"
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.51"
    )
    subprocess.run(
        [runner, "-m", "evaluation.multigen_depth._score"], env=env, check=True
    )


if __name__ == "__main__":
    main()
