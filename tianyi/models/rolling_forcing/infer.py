"""Generate videos with the official RollingForcing DMD sampler."""

import argparse
import json
import shutil
import subprocess
import sys
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download, snapshot_download

AUTHOR = Path("/opt/tianyi/rolling-forcing")


def generate(work, checkpoint, sampling, requests):
    prompts = work / "prompts.txt"
    prompts.write_text(
        "".join(request["prompt"] + "\n" for request in requests), encoding="utf-8"
    )
    videos = work / "videos"
    subprocess.run(
        [
            sys.executable,
            AUTHOR / "inference.py",
            "--config_path",
            AUTHOR / sampling["author_config"],
            "--checkpoint_path",
            checkpoint,
            "--data_path",
            prompts,
            "--output_folder",
            videos,
            "--num_output_frames",
            str(sampling["latent_frames"]),
            "--num_samples",
            "1",
            "--seed",
            str(requests[0]["seed"]),
            "--save_with_index",
        ],
        cwd=work,
        check=True,
    )
    for index, request in enumerate(requests):
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(videos / f"{index}-0_regular.mp4", output)


def main(*, per_prompt=False):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("/outputs/rolling-forcing.mp4")
    )
    args = parser.parse_args()

    if args.requests:
        with args.requests.open(encoding="utf-8") as file:
            requests = [json.loads(line) for line in file]
    else:
        requests = [vars(args)]
    if any(len(request["prompt"].strip().splitlines()) != 1 for request in requests):
        parser.error("Provide one line of text per prompt.")

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = Path(hf_hub_download(**config["checkpoint"])).resolve()
    wan = Path(snapshot_download(**config["wan"])).resolve()

    with TemporaryDirectory(prefix="rolling-forcing-") as directory:
        work = Path(directory)
        (work / "configs").symlink_to(AUTHOR / "configs", target_is_directory=True)
        (work / "wan_models").mkdir()
        (work / "wan_models/Wan2.1-T2V-1.3B").symlink_to(wan, target_is_directory=True)
        if per_prompt:
            for request in requests:
                generate(work, checkpoint, config["sampling"], [request])
            return

        # The author CLI increments its starting seed once per prompt.
        groups = groupby(enumerate(requests), key=lambda row: row[1]["seed"] - row[0])
        for _, group in groups:
            generate(
                work, checkpoint, config["sampling"], [request for _, request in group]
            )


if __name__ == "__main__":
    main()
