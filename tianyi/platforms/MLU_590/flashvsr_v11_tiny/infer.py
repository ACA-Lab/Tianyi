"""Restore video with FlashVSR v1.1 Tiny on MLU590."""

from pathlib import Path

from utils.utils import Causal_LQ4x_Proj

from tianyi.models.flashvsr import load, main

CONFIG = Path(__file__).resolve().parents[3] / "models/flashvsr_v11_tiny/config.json"


def load_model():
    return load(CONFIG, Causal_LQ4x_Proj, device="mlu:0")


if __name__ == "__main__":
    main(load_model)
