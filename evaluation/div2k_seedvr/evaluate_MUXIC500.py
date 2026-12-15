"""Restore 100 DIV2K crops on MetaX C500 and score the RGB outputs on CPU."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.div2k_seedvr.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["seedvr2_3b"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "div2k_seedvr_muxic500"
    runner = ROOT / "scripts/run_muxic500.sh"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    env["TIANYI_MUXI_OMP_NUM_THREADS"] = "6"
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/seedvr2:/opt/tianyi/diffusers-0.35:/opt/tianyi/qwen-edit-sdpa"
    )
    subprocess.run(
        [
            runner,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=1",
            "-m",
            "evaluation.div2k_seedvr.generate",
            "--model",
            args.model,
        ],
        env=env,
        check=True,
    )
    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/clean-fid"
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.div2k_seedvr.score"], env=env, check=True
    )


if __name__ == "__main__":
    main()
