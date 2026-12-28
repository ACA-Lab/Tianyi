"""Generate six views per GSO object on Ascend 910B and score them on CPU."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.ascend910b import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/zero123plus_v11/gso100-ascend910b",
    )
    output = parser.parse_args().output_dir.resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_ascend910b.sh"
    runner = ROOT / "tianyi/platforms/Ascend_910B/zero123plus_v11/run.sh"
    for command in (
        [launcher, "-m", "evaluation.gso_zero123plus.prepare"],
        [runner, "--requests", "/outputs/requests.jsonl"],
        [launcher, "-m", "evaluation.gso_zero123plus.score", "--device", "cpu"],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
