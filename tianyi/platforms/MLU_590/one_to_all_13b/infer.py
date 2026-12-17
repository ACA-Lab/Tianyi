"""Animate a reference using One-to-All 1.3B's prepared pose controls."""

import argparse
import json
from pathlib import Path

from tianyi.models.one_to_all import run_author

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
    import torch
    import torch_mlu  # noqa: F401
    from diffusers.utils import import_utils

    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    import_utils._xformers_available = False
    import one_to_all_author as author

    config = json.loads(CONFIG.read_text())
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
    run_author(author, config, tasks, args.output_dir)


if __name__ == "__main__":
    main()
