"""Evaluate Cosmos3 Super on the 99 shared GenEval prompts."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.cosmos3_geneval.protocol import POSITIONS, write_paired_requests
from evaluation.geneval.evaluate import PROMPTS, ROOT, run_inference
from evaluation.geneval.evaluate_MLU590 import CONTAINER, MODELS, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=["cosmos3_super_t2i"], default="cosmos3_super_t2i"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/cosmos3_super_t2i/geneval99"
    )
    parser.add_argument(
        "--score-only", action="store_true", help="Score the existing 99 images."
    )
    args = parser.parse_args()

    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(directory)}
    scorer = [CONTAINER, "--geneval-cpu"]
    rows = subprocess.check_output(
        [*scorer, "-c", f"print(open({PROMPTS!r}).read())"], text=True, env=env
    ).splitlines()
    prompts = [json.loads(rows[i]) for i in POSITIONS]
    if not args.score_only:
        write_paired_requests(directory, prompts)
        run_inference(MODELS / args.model / "run.sh", directory, env)

    metrics = score(directory, prompts, scorer, env)
    print(
        f"GenEval ({metrics['geneval_records']} images): {metrics['geneval_overall']:.5f}"
    )


if __name__ == "__main__":
    main()
