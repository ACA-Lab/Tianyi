"""Animate a reference using One-to-All 1.3B's prepared pose controls."""

import argparse
import json
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

CONFIG = Path(__file__).with_name("config.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--control-dir", type=Path)
    source.add_argument("--requests", type=Path)
    parser.add_argument("--prompt", default="A person moving naturally in the scene.")
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/generated"))
    args = parser.parse_args()
    requests = (
        [json.loads(line) for line in args.requests.read_text().splitlines()]
        if args.requests
        else [
            {
                "name": "animation",
                "control_dir": str(args.control_dir),
                "prompt": args.prompt,
            }
        ]
    )
    import one_to_all_author as author

    config = json.loads(CONFIG.read_text())
    base = Path(snapshot_download(**config["base"]))
    checkpoint = snapshot_download(**config["checkpoint"])
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    tasks = [
        (
            row["name"],
            str(Path(row["control_dir"]).resolve()),
            "",
            "",
            config["image_guidance"],
            config["pose_guidance"],
            row["prompt"],
        )
        for row in requests
    ]
    split = author.build_split_plan

    def split_clip(frames):
        return [(0, frames)] if frames <= author.MAIN_CHUNK else split(frames)

    author.build_split_plan = split_clip
    author.model_path = str(base)
    author.vae_path = str(base / "vae")
    os.chdir(Path(author.__file__).parent)
    with TemporaryDirectory(dir=output) as directory:
        author.output_base_dir = directory
        author.unified_worker(0, 1, tasks, checkpoint)
        for batch in Path(directory).iterdir():
            for path in batch.iterdir():
                destination = output / path.name
                if path.is_dir():
                    copytree(path, destination, dirs_exist_ok=True)
                else:
                    path.replace(destination)


if __name__ == "__main__":
    main()
