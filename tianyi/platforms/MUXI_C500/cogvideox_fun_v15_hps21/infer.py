"""Generate CogVideoX-Fun HPS2.1 videos on MetaX C500."""

import os
from pathlib import Path

from tianyi.models.cogvideox_fun_inpaint import generate
from tianyi.models.cogvideox_fun_v15_hps21 import infer

if __name__ == "__main__":
    os.environ["VIDEOX_ATTENTION_TYPE"] = "TORCH_SDPA"
    generate(Path(infer.__file__).with_name("config.json"), image_conditioned=False)
