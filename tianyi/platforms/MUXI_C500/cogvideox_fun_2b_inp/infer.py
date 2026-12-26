"""Animate a reference image with CogVideoX-Fun 2B InP on MetaX C500."""

import os
from pathlib import Path

from tianyi.models.cogvideox_fun_2b_inp import infer

if __name__ == "__main__":
    os.environ["VIDEOX_ATTENTION_TYPE"] = "SDPA"
    infer.generate(Path(infer.__file__).with_name("config.json"))
