"""Animate a face with KDTalker from a portrait and driving audio."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download


def main(*, include_detector=True):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portrait", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = ["ckpts/*", "pretrained_weights/liveportrait/*"]
    if include_detector:
        files.append("pretrained_weights/insightface/models/buffalo_l/*.onnx")
    snapshot = Path(
        snapshot_download(
            "ChaolongYang/KDTalker",
            revision="9a944da6028cb344bbc17e720f666e7a6f4209ac",
            allow_patterns=files,
        )
    )
    source = Path(os.environ["TIANYI_KDTALKER_SOURCE"])
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        work = Path(scratch) / "kdtalker"
        shutil.copytree(source, work)
        (work / "ckpts").symlink_to(snapshot / "ckpts", target_is_directory=True)
        (work / "pretrained_weights").symlink_to(
            snapshot / "pretrained_weights", target_is_directory=True
        )
        (work / "KDTalker.pth").symlink_to(snapshot / "ckpts/KDTalker.pth")
        generated = work / "generated.mp4"
        subprocess.run(
            [
                sys.executable,
                str(work / "inference.py"),
                "-source_image",
                str(args.portrait.resolve()),
                "-driven_audio",
                str(args.audio.resolve()),
                "-output",
                str(generated),
            ],
            cwd=work,
            check=True,
        )
        generated.replace(output)


if __name__ == "__main__":
    main()
