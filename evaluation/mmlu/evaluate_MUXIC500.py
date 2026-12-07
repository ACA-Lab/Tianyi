"""Evaluate MetaX C500 language-model accuracy on the full MMLU test split."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=(
            "gemma_2_2b_it",
            "gemma_2b",
            "llama_3_2_1b_instruct",
            "llm_jp_3_1_8b",
            "qwen3_8b",
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "mmlu-muxic500"
    command = [
        ROOT / "scripts/run_muxic500.sh",
        "-m",
        "evaluation.mmlu.score",
        "--model",
        args.model,
        "--output-dir",
        "/outputs",
    ]
    if args.model == "llama_3_2_1b_instruct":
        command.extend(("--attn-implementation", "eager"))
    subprocess.run(
        command,
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/lm-eval",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
