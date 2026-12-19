"""Restore degraded portraits with PMRF on MLU590."""

import random
from functools import partial
from pathlib import Path

import numpy as np
import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.pmrf import infer
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision


def source_noise(seed, estimate):
    noise, _ = normal_noise(seed, estimate.numel())
    # CUDA returns positive zero for exact zeros in this FP32 draw.
    noise[noise == 0] = 0
    return torch.from_numpy(noise).reshape_as(estimate).to(estimate.device)


def load_model(config):
    model = infer.load_model(config, device="mlu:0")
    model.freeze()
    return model


@torch.inference_mode()
def restore(model, request, sampling):
    seed = request["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.mlu.manual_seed_all(seed)
    model.source_noise = partial(source_noise, seed)
    infer.restore(model, request, sampling, device="mlu:0")


if __name__ == "__main__":
    set_precision()
    torch.set_num_threads(8)
    run_cli(
        load_model,
        restore,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
