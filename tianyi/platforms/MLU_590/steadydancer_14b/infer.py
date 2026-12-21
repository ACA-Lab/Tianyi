"""Generate SteadyDancer clips on one MLU590."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_mlu  # noqa: F401

from tianyi.models.steadydancer_14b.infer import (
    checkpoint,
    create_pipeline,
    generate_sample,
)
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()

    torch.mlu.set_device(0)
    set_precision()
    with TemporaryDirectory() as directory:
        weights = Path(directory)
        checkpoint(weights)
        pipeline = create_pipeline(weights, device=0, rank=0, distributed=False)
        for row in json.loads(args.manifest.read_text()):
            generate_sample(pipeline, row, rank=0, offload=True)


if __name__ == "__main__":
    main()
