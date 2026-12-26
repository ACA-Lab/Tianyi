"""Prepare the shared four-file X-Dance input on an A100."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.xdance_pose.evaluate import download, sample_driver
from tianyi.models.wan22_animate.infer import (
    MODEL,
    POSE_WEIGHTS,
    pad_fixture,
    preprocess,
)


def main():
    from huggingface_hub import snapshot_download

    weights = Path(snapshot_download(**MODEL, allow_patterns=POSE_WEIGHTS))
    output = Path("/outputs/xdance-input")
    output.mkdir(exist_ok=True)
    with TemporaryDirectory() as directory:
        work = Path(directory)
        download(work)
        sample_driver(work)
        sample = work / "sample.mp4"
        source = preprocess(weights, work / "reference.png", sample, (640, 360), work)
        padded = work / "padded"
        padded.mkdir()
        pad_fixture(source, padded, 640 * 360, 8)
        shutil.copytree(padded, output, dirs_exist_ok=True)
        shutil.copyfile(sample, output / sample.name)


if __name__ == "__main__":
    main()
