"""Generate and score the 99 shared Cosmos3 GenEval prompts."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.cosmos3_geneval.protocol import POSITIONS, write_paired_requests
from evaluation.geneval.evaluate import ROOT, load_prompts, score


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
        subprocess.run(
            [
                ROOT / "scripts/run_a100.sh",
                "a100-cu124-cosmos3",
                "python",
                "-m",
                "evaluation.cosmos3_geneval.generate",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )

    metrics = score(directory, prompts, env)
    print(
        f"GenEval ({metrics['geneval_records']} images): {metrics['geneval_overall']:.5f}"
    )


if __name__ == "__main__":
    main()
