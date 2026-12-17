"""Generate and score COCO captions with MLU590."""

import argparse
from pathlib import Path

from evaluate import ROOT, evaluate

MODELS = ROOT / "tianyi/platforms/MLU_590"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "llava_llama3_8b_v11",
            "qwen25_vl_3b_instruct",
            "qwen25_vl_7b_instruct",
            "qwen3_vl_4b_instruct",
            "qwen3_vl_8b_instruct",
            "qwen3_vl_8b_thinking_max_gguf",
        ],
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "coco_caption25-mlu590"
    benchmark = [
        ROOT / "scripts/run_mlu590.sh",
        "--coco-caption",
        "-m",
        "evaluation.coco_caption._benchmark",
    ]
    evaluate(benchmark, MODELS / args.model / "run.sh", output)


if __name__ == "__main__":
    main()
