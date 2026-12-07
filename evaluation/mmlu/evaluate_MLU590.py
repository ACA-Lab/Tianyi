"""Run all 57 subjects of five-shot MMLU on MLU590."""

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
            "gemma_3_12b_it_qat",
            "gemma_2b",
            "llama_3_2_1b_instruct",
            "llm_jp_3_1_8b",
            "qwen3_8b",
            "t5gemma_2b_ul2_it",
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "mmlu-mlu590"
    runtime = {
        "gemma_3_12b_it_qat": "--mmlu-tr450",
        "qwen3_8b": "--mmlu-tr451",
        "t5gemma_2b_ul2_it": "--mmlu-tr581",
    }.get(args.model, "--mmlu")
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            runtime,
            "-m",
            "evaluation.mmlu.score_MLU590",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
