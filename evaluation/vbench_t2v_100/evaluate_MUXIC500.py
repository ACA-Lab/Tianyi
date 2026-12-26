"""Generate and score the 100 frozen Zeroscope XL clips on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.vbench_t2v_100.evaluate import ROOT, write_requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/zeroscope_v2_xl/vbench-muxic500",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        write_requests(output)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/zeroscope_v2_xl/run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
    )
    subprocess.run(
        [ROOT / "scripts/run_muxic500.sh", "-m", "evaluation.vbench_t2v_100.score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
