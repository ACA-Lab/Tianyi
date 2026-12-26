"""Evaluate OminiControl subject retrieval on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT

EVALUATOR = "evaluation.ominicontrol_gso30.evaluate"
MODEL = ROOT / "tianyi/platforms/MUXI_C500/ominicontrol_subject"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/ominicontrol-gso30/muxic500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/ominicontrol:/opt/tianyi/transformers-4.53:"
            "/opt/tianyi/stream-diffvsr/deps:"
            "/opt/tianyi/lucidfusion/deps"
        ),
    }
    cpu = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m", EVALUATOR]
    if not args.score_only:
        subprocess.run([*cpu, "prepare", "--work-dir", "/outputs"], env=env, check=True)
        requests = []
        for index in range(2):
            requests.extend(
                json.loads((args.output_dir / f"requests_{index}.json").read_text())
            )
        (args.output_dir / "requests.json").write_text(json.dumps(requests, indent=2))
        subprocess.run(
            [MODEL / "run.sh", "--requests", "/outputs/requests.json"],
            env=env,
            check=True,
        )
    subprocess.run([*cpu, "score", "--work-dir", "/outputs"], env=env, check=True)


if __name__ == "__main__":
    main()
