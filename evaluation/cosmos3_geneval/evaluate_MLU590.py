"""Evaluate Cosmos3 Super on the first 100 GenEval prompts."""

import argparse
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.geneval.evaluate import PROMPTS, ROOT, summarize, write_requests

RUN = ROOT / "scripts/run_mlu590.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=["cosmos3_super_t2i"], default="cosmos3_super_t2i"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/cosmos3_super_t2i/geneval100"
    )
    parser.add_argument(
        "--score-only", action="store_true", help="Score the existing 100 images."
    )
    args = parser.parse_args()

    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(directory)}
    run = partial(subprocess.run, env=env, check=True)
    scorer = [RUN, "--geneval-cpu"]
    rows = run(
        [*scorer, "-c", f"print(open({PROMPTS!r}).read())"],
        capture_output=True,
        text=True,
    )
    prompts = [json.loads(row) for row in rows.stdout.splitlines()[:100]]
    if len(prompts) != 100:
        raise ValueError("Expected 100 GenEval prompts")
    if not args.score_only:
        write_requests(directory, prompts)
        run(
            [RUN, "--cosmos3-super", "-m", "evaluation.cosmos3_geneval.generate_MLU590"]
        )

    run(
        [
            *scorer,
            "-m",
            "evaluation.geneval._detect",
            "/outputs/images",
            "/outputs/geneval_results.jsonl",
        ]
    )
    metrics = summarize(directory / "geneval_results.jsonl", prompts)
    (directory / "geneval_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    print(
        f"GenEval ({metrics['geneval_records']} images): {metrics['geneval_overall']:.5f}"
    )


if __name__ == "__main__":
    main()
