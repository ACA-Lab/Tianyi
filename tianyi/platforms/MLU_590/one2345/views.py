"""Generate the eight principal and 32 nearby views used for reconstruction."""

import os
import random
import sys
from pathlib import Path

import numpy as np
import run
import torch
from PIL import Image

from tianyi.platforms.MLU_590.precision import set_precision


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mlu.manual_seed_all(seed)


def generate_views(image, output, seed, weights):
    set_precision()
    torch.mlu.set_device(0)
    torch.set_num_threads(4)
    os.environ["SAM_CHECKPOINT"] = str(weights / "sam_vit_h_4b8939.pth")
    os.environ["ELEVATION_CHECKPOINT"] = str(
        weights / "elevation_estimate/utils/weights/indoor_ds_new.ckpt"
    )
    predictor = run.sam_init(0)
    set_seed(seed)
    with Image.open(image) as original, torch.no_grad():
        prepared = run.preprocess(predictor, original)
    prepared.save(output / "preprocessed.png")
    del predictor
    torch.mlu.empty_cache()

    model = run.init_model(
        "mlu:0", str(weights / "zero123-xl.ckpt"), half_precision=True
    )["turncam"]
    set_seed(seed)
    elevation, _ = run.stage1_run(
        model, "mlu:0", str(output), prepared.convert("RGB"), scale=3, ddim_steps=75
    )
    run.stage2_run(model, "mlu:0", str(output), elevation, scale=3, stage2_steps=50)


if __name__ == "__main__":
    generate_views(
        Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    )
