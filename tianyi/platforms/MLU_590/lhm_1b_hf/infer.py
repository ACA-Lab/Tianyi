"""Reconstruct a canonical 40,000-splat avatar from one image."""

import argparse
import json
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch_mlu  # noqa: F401

from tianyi.models.lhm import checkpoint, reconstruct

CONFIG = Path(__file__).resolve().parents[3] / "models/lhm_1b_hf/config.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    source = Path(os.environ["LHM_SOURCE"])
    image, output = args.image.resolve(), args.output.resolve()
    if not (
        source / "pretrained_models/human_model_files/smplx/SMPLX_NEUTRAL.npz"
    ).is_file():
        raise FileNotFoundError(
            "Run scripts/prepare_lhm.sh to install the licensed LHM priors"
        )
    config = json.loads(CONFIG.read_text())
    weights = checkpoint(config)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.mlu.set_device(0)
    torch.mlu.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = True
    torch.mlu.set_per_process_memory_fraction(0.75, device=0)

    os.chdir(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        result = reconstruct(config, image, Path(work), weights, device="mlu:0")
        result.replace(output)


if __name__ == "__main__":
    main()
