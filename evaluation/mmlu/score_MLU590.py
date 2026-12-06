"""Score the full five-shot MMLU suite on MLU590."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

from .score import score_tasks

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(
        (ROOT / "tianyi/models" / args.model / "config.json").read_text()
    )
    if args.model == "llama_3_2_1b_instruct":
        config["model_args"] = {"chat_template_args": {"date_string": "17 Nov 2026"}}
    score_tasks(
        config,
        snapshot_download(**config["checkpoint"]),
        "mmlu",
        args.output_dir / "results.json",
        device="mlu:0",
        harness="tianyi.platforms.MLU_590.mmlu",
    )


if __name__ == "__main__":
    main()
