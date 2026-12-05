"""Restore images with DiffBIR v1 General on MLU590."""

from functools import partial

import pytorch_lightning as pl
import torch

from tianyi.models.diffbir_v1_general.infer import load_model, main, upscale
from tianyi.platforms.MLU_590.precision import set_precision

CHECKPOINTS = {
    "general_full_v1.ckpt": "b511f6be75f60efc507af2c0add70b0551aa8a227d723470820008511785f12a",
    "general_swinir_v1.ckpt": "577b8f84815d324e5ee17ef3c85d8bc9b7ebd05b20a6d61a5452b66e7e24dcaf",
}


def seed_everything(seed):
    pl.seed_everything(seed)
    torch.mlu.manual_seed_all(seed)


if __name__ == "__main__":
    set_precision()
    main(
        load=partial(load_model, "mlu:0", checkpoint_hashes=CHECKPOINTS),
        restore=partial(upscale, seed_everything=seed_everything),
    )
