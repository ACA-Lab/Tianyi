"""Generate a video from text with CogVideoX-Fun V1.5 5B InP on MLU590."""

import sys

from tianyi.platforms.MLU_590.cogvideox_fun import run

if __name__ == "__main__":
    sys.modules["xformers"] = None
    sys.modules["transformer_engine"] = None
    run("cogvideox_fun_v15_5b_inp", __doc__, resident=False, image_conditioned=False)
