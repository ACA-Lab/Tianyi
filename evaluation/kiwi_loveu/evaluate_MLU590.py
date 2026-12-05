"""Generate the 15 Kiwi-Edit clips and score them with PickScore v1."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN_MLU = ROOT / "scripts/run_mlu590.sh"
BENCHMARK = ["-m", "evaluation.kiwi_loveu._benchmark_MLU590"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("kiwi_edit_5b",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or Path("outputs") / args.model / "loveu-tgve15-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run([RUN_MLU, *BENCHMARK, "prepare"], env=env, check=True)
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run([RUN_MLU, "--pickscore", *BENCHMARK, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
