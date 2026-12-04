"""Generate a video with the native DCM Hunyuan sampler."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

SOURCE = Path("/opt/tianyi/dcm")


def generate(prompt, seed, output, weights, sampling):
    with TemporaryDirectory(prefix="dcm-") as directory:
        work = Path(directory)
        prompt_path = work / "prompt.txt"
        prompt_path.write_text(prompt + "\n", encoding="utf-8")
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=1",
            SOURCE / "fastvideo/sample/inference_hy.py",
            "--model_path",
            f"{weights}/",
            "--output_path",
            work,
            "--prompt_path",
            prompt_path,
            "--seed",
            str(seed),
            "--flow-reverse",
            "--cpu_offload",
        ]
        for name, value in sampling.items():
            command.extend((f"--{name}", str(value)))
        subprocess.run(command, cwd=SOURCE, check=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(work / "sample-0.mp4", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("/outputs/dcm.mp4"))
    args = parser.parse_args()

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    weights = Path(snapshot_download(**config["weights"])) / "DCM_HY"
    if args.requests:
        with args.requests.open(encoding="utf-8") as requests:
            for line in requests:
                request = json.loads(line)
                generate(
                    request["prompt"],
                    request["seed"],
                    Path(request["output"]),
                    weights,
                    config["sampling"],
                )
    else:
        generate(args.prompt, args.seed, args.output, weights, config["sampling"])


if __name__ == "__main__":
    main()
