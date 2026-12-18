"""Generate and score the 15 LibriSpeech-conditioned clips on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.wan_s2v_syncnet.evaluate import ROOT


def evaluate_avatar(output, model, fixtures):
    runner = ROOT / "scripts/run_muxic500.sh"
    launcher = ROOT / "tianyi/platforms/MUXI_C500" / model / "run.sh"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            runner,
            "--cpu",
            "-m",
            "evaluation.wan_s2v_syncnet._dataset",
            "--fixtures",
            fixtures,
            "--synthetic-portrait",
        ],
        env={
            **env,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/reactivegwm:/opt/tianyi/humo/deps",
        },
        check=True,
    )
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/syncnet:/opt/tianyi/syncnet/deps:/opt/tianyi/latentsync/deps"
    )
    subprocess.run(
        [
            runner,
            "-m",
            "evaluation.wan_s2v_syncnet._score",
            "--fixtures",
            fixtures,
            "--muxed-audio",
        ],
        env=env,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/wan22_s2v_14b_q6_k-muxic500"),
    )
    output = parser.parse_args().output_dir.resolve()
    runner = ROOT / "scripts/run_muxic500.sh"
    model = ROOT / "tianyi/platforms/MUXI_C500/wan22_s2v_14b_q6_k/run.sh"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}

    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.wan_s2v_syncnet._dataset"],
        env=env,
        check=True,
    )
    subprocess.run(
        [model, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    env["TIANYI_MUXI_OMP_NUM_THREADS"] = "8"
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/syncnet:/opt/tianyi/syncnet/deps:/opt/tianyi/latentsync/deps"
    )
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.wan_s2v_syncnet._score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
