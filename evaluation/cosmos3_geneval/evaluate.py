"""Generate and score the 99 shared Cosmos3 GenEval prompts."""

import argparse
import os
from pathlib import Path

from evaluation.cosmos3_geneval.protocol import POSITIONS, write_paired_requests
from evaluation.geneval.evaluate import ROOT, load_prompts, run_inference, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/cosmos3_super_t2i/geneval99")
    )
    parser.add_argument(
        "--score-only", action="store_true", help="Score the existing 99 images."
    )
    args = parser.parse_args()

    directory = args.output_dir.resolve()
    prompts = load_prompts(len(POSITIONS), indices=POSITIONS)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(directory)}
    if not args.score_only:
        directory.mkdir(parents=True, exist_ok=True)
        write_paired_requests(directory, prompts)
        # Release the offloaded transformer between groups to limit host memory use.
        run_inference(
            ROOT / "tianyi/models/cosmos3_super_t2i/run.sh",
            directory,
            env,
            group_size=4,
        )

    metrics = score(directory, prompts, env)
    print(
        f"GenEval ({metrics['geneval_records']} images): {metrics['geneval_overall']:.5f}"
    )


if __name__ == "__main__":
    main()
