"""Restore video with the FlashVSR v1.1 Tiny checkpoint."""

from pathlib import Path

from utils.utils import Causal_LQ4x_Proj

from tianyi.models.flashvsr import load, main


def load_model():
    return load(Path(__file__).with_name("config.json"), Causal_LQ4x_Proj)


if __name__ == "__main__":
    main(load_model)
