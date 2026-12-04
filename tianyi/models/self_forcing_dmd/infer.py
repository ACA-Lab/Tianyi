"""Generate a video with the native Self-Forcing DMD sampler."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download, snapshot_download

SOURCE = Path("/opt/tianyi/self-forcing")


def generate(prompt, seed, output, checkpoint, wan, sampling):
    with TemporaryDirectory(prefix="self-forcing-") as directory:
        work = Path(directory)
        (work / "configs").symlink_to(SOURCE / "configs", target_is_directory=True)
        (work / "wan_models").mkdir()
        (work / "wan_models/Wan2.1-T2V-1.3B").symlink_to(wan, target_is_directory=True)
        prompt_path = work / "prompt.txt"
        prompt_path.write_text(prompt + "\n", encoding="utf-8")
        videos = work / "videos"
        subprocess.run(
            [
                sys.executable,
                SOURCE / "inference.py",
                "--config_path",
                sampling["author_config"],
                "--output_folder",
                videos,
                "--checkpoint_path",
                checkpoint,
                "--data_path",
                prompt_path,
                "--num_output_frames",
                str(sampling["latent_frames"]),
                "--seed",
                str(seed),
                "--use_ema",
                "--save_with_index",
            ],
            cwd=work,
            check=True,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(videos / "0-0_ema.mp4", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("/outputs/self-forcing.mp4")
    )
    args = parser.parse_args()

    recipe = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = hf_hub_download(**recipe["checkpoint"])
    wan = snapshot_download(**recipe["wan"])
    sampling = recipe["sampling"]
    if args.requests:
        with args.requests.open(encoding="utf-8") as requests:
            for line in requests:
                request = json.loads(line)
                generate(
                    request["prompt"],
                    request["seed"],
                    Path(request["output"]),
                    checkpoint,
                    wan,
                    sampling,
                )
    else:
        generate(args.prompt, args.seed, args.output, checkpoint, wan, sampling)


if __name__ == "__main__":
    main()
