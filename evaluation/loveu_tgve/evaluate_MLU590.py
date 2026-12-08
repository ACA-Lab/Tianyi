"""Run the 15-video LOVEU-TGVE evaluation on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["temporalnet_xl"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "loveu-tgve15-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    runtime = [ROOT / "scripts/run_mlu590.sh", "--temporalnet-xl"]
    model = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"

    subprocess.run(
        [*runtime, "-m", "evaluation.loveu_tgve._benchmark", "prepare"],
        env=env,
        check=True,
    )
    subprocess.run(
        [model, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [*runtime, "-m", "evaluation.loveu_tgve._score_MLU590", "score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
