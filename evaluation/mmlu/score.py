"""Run the pinned EleutherAI MMLU tasks and write the official results and sample logs."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(
        (Path("tianyi/models") / args.model / "config.json").read_text()
    )
    model_path = snapshot_download(**config["checkpoint"])
    subprocess.run(
        [
            sys.executable,
            "-m",
            "lm_eval",
            "run",
            "--model",
            "hf",
            "--model_args",
            f"pretrained={model_path}",
            "dtype=bfloat16",
            f"max_length={config['max_length']}",
            "trust_remote_code=False",
            "use_fast_tokenizer=True",
            "--tasks",
            "mmlu",
            "--num_fewshot",
            "5",
            "--batch_size",
            str(config.get("batch_size", 1)),
            "--device",
            "cuda:0",
            "--seed",
            "42,42,42,42",
            *config["chat_options"],
            "--log_samples",
            "--output_path",
            str(args.output_dir),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
