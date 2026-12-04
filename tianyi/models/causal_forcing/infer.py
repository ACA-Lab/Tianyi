"""Generate videos with the official chunkwise Causal Forcing sampler."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download, snapshot_download

AUTHOR = Path("/opt/tianyi/causal-forcing")


def generate(work, checkpoint, sampling, prompt, seed, output):
    prompt = prompt.strip()
    filename = prompt[:100] + ".mp4"
    if len(prompt.splitlines()) != 1 or "/" in filename:
        raise ValueError("Provide one line whose first 100 characters contain no '/'.")
    prompts = work / "prompt.txt"
    prompts.write_text(prompt + "\n", encoding="utf-8")
    videos = work / "videos"
    subprocess.run(
        [
            sys.executable,
            AUTHOR / "inference.py",
            "--config_path",
            sampling["author_config"],
            "--checkpoint_path",
            checkpoint,
            "--data_path",
            prompts,
            "--output_folder",
            videos,
            "--num_output_frames",
            str(sampling["latent_frames"]),
            "--seed",
            str(seed),
        ],
        cwd=work,
        check=True,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(videos / filename, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("/outputs/causal-forcing.mp4")
    )
    args = parser.parse_args()

    recipe = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = Path(hf_hub_download(**recipe["checkpoint"])).resolve()
    wan = Path(snapshot_download(**recipe["wan"])).resolve()

    if args.requests:
        with args.requests.open(encoding="utf-8") as file:
            requests = [json.loads(line) for line in file]
    else:
        requests = [vars(args)]

    with TemporaryDirectory(prefix="causal-forcing-") as directory:
        work = Path(directory)
        (work / "configs").symlink_to(AUTHOR / "configs", target_is_directory=True)
        (work / "wan_models").mkdir()
        (work / "wan_models/Wan2.1-T2V-1.3B").symlink_to(wan, target_is_directory=True)
        for request in requests:
            generate(
                work,
                checkpoint,
                recipe["sampling"],
                request["prompt"],
                request["seed"],
                Path(request["output"]),
            )


if __name__ == "__main__":
    main()
