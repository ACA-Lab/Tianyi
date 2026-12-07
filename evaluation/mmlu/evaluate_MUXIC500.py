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
            "gemma_3_12b_it_qat",
            "llama_3_2_1b_instruct",
            "llm_jp_3_1_8b",
            "qwen3_8b",
            "t5gemma_2b_ul2_it",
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
    pythonpath = "/opt/tianyi/lm-eval"
    if args.model == "t5gemma_2b_ul2_it":
        pythonpath = f"/opt/tianyi/transformers-5.8:{pythonpath}"
    if args.model == "gemma_3_12b_it_qat":
        command.append("--single-device")
        pythonpath = f"/opt/tianyi/transformers-4.50:{pythonpath}"
    subprocess.run(
        command,
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": pythonpath,
        },
        check=True,
    )


if __name__ == "__main__":
    main()
