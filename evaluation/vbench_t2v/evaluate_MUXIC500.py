"""Evaluate MetaX C500 video generation on the frozen VBench T2V prompts."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.vbench_t2v.evaluate import ROOT, write_requests

FRAMES = {"modelscope_damo_t2v_native": 16, "zeroscope_v2_576w": 24}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=FRAMES)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "vbench-t2v15-muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if not args.score_only:
        launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
        write_requests(output, {})
        subprocess.run(
            [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
        )

    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.vbench_t2v._score_MUXIC500",
            "--expected-frames",
            str(FRAMES[args.model]),
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
