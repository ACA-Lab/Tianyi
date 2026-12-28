"""Score the SHARP CoreML companion on DTU scan 103 with Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.sharp_dtu.evaluate import ROOT, source_args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/sharp_coreml_cuda/dtu-ascend910b",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/sharp/src:/opt/tianyi/sharp",
    }
    runner = ROOT / "scripts/run_ascend910b.sh"
    subprocess.run([runner, "-m", "evaluation.sharp_dtu.prepare"], env=env, check=True)
    if not args.score_only:
        launcher = ROOT / "tianyi/platforms/Ascend_910B/sharp_coreml_cuda/run.sh"
        subprocess.run([launcher, *source_args(output)], env=env, check=True)
    subprocess.run(
        [runner, "-m", "evaluation.sharp_dtu.render_ascend910b"], env=env, check=True
    )


if __name__ == "__main__":
    main()
