"""Generate the first 100 GenEval prompts on Ascend 910B and score them on CPU."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.geneval.evaluate import ROOT, load_prompts, score, write_requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    model = ROOT / "tianyi/platforms/Ascend_910B" / args.model
    output = args.output_dir or ROOT / "outputs" / args.model / "geneval100-ascend910b"
    output.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(100)
    write_requests(output, prompts)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [model / "run.sh", "--requests", "/outputs/requests.jsonl"],
        env=env,
        check=True,
    )
    metrics = score(output, prompts, env, device="cpu")
    print(f"GenEval (100 images): {metrics['geneval_overall']:.5f} · {output}")


if __name__ == "__main__":
    main()
