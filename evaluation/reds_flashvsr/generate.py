"""Restore the three overlapping FlashVSR windows of REDS validation sequence 027."""

import argparse
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.reds_flashvsr.protocol import WINDOWS, video_name
from evaluation.reds_seedvr.data import frame_paths
from tianyi.models.flashvsr import restore


def main(*, model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    inputs = frame_paths("input")
    model = import_module(f"{model_package}.{args.model}.infer").load_model()
    for start, stop, _ in WINDOWS:
        with TemporaryDirectory() as window:
            for frame in inputs[start:stop]:
                (Path(window) / frame.name).symlink_to(frame)
            restore(model, window, args.output_dir / video_name(start), seed=42 + start)


if __name__ == "__main__":
    main()
