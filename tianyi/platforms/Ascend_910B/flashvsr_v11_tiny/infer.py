"""Upscale a clip with FlashVSR v1.1 Tiny and its causal projector."""

from pathlib import Path

from utils.utils import Causal_LQ4x_Proj

from tianyi.models.flashvsr import main
from tianyi.models.flashvsr_v11_tiny import infer
from tianyi.platforms.Ascend_910B.flashvsr_tiny.infer import load


def load_model():
    return load(Path(infer.__file__).with_name("config.json"), Causal_LQ4x_Proj)


if __name__ == "__main__":
    main(load_model)
