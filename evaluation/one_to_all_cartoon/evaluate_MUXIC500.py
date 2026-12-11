"""Run the One-to-All cartoon subject-similarity benchmark on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.one_to_all_cartoon.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/one_to_all_14b_muxic500")
    )
    output = parser.parse_args().output_dir.resolve()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/one-to-all/video-generation:/opt/tianyi/one-to-all/runtime-14b:"
            "/opt/tianyi/one-to-all/deps:/opt/tianyi/transformers-4.57"
        ),
    }
    runner = ROOT / "scripts/run_muxic500.sh"
    launcher = ROOT / "tianyi/platforms/MUXI_C500/one_to_all_14b/run.sh"
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.one_to_all_cartoon._prepare"],
        env=env,
        check=True,
    )
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
    )
    subprocess.run(
        [
            runner,
            "--cpu",
            "-m",
            "evaluation.one_to_all_cartoon._score",
            "--device",
            "cpu",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
