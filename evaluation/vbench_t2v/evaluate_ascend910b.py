"""Generate the 15 VBench videos on one Ascend 910B and score all 16 dimensions."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.vbench_t2v.evaluate import ROOT, write_requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = json.loads(
        (ROOT / "tianyi/models" / args.model / "config.json").read_text()
    )
    model = ROOT / "tianyi/platforms/Ascend_910B" / args.model
    output = args.output_dir or ROOT / "outputs" / args.model / "vbench-ascend910b"
    write_requests(output, config)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [model / "run.sh", "--requests", "/outputs/requests.jsonl"],
        env=env,
        check=True,
    )
    env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/vbench:/opt/pixart"
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.vbench_t2v._score_ascend910b",
            "--device",
            "cpu",
            "--expected-frames",
            str(config["sampling"]["num_frames"]),
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
