"""Generate video from text with CogVideoX-Fun V1.5 5B InP on MetaX C500."""

import os
from pathlib import Path

from tianyi.models.cogvideox_fun_inpaint import generate
from tianyi.models.cogvideox_fun_v15_5b_inp import infer as reference

if __name__ == "__main__":
    os.environ["VIDEOX_ATTENTION_TYPE"] = "TORCH_SDPA"
    generate(Path(reference.__file__).with_name("config.json"), image_conditioned=False)
