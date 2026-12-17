"""Animate a reference image with CogVideoX-Fun 2B InP on MLU590."""

import sys

from tianyi.platforms.MLU_590.cogvideox_fun import run

if __name__ == "__main__":
    # Use PyTorch SDPA without loading optional attention backends.
    sys.modules["xformers"] = None
    sys.modules["transformer_engine"] = None
    run("cogvideox_fun_2b_inp", __doc__, resident=False)
