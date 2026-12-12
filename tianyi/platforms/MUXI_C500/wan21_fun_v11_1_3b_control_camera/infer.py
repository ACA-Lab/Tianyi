"""Generate Wan2.1 Fun videos with a fixed camera path on MetaX C500."""

import os
from pathlib import Path

from tianyi.models.wan21_fun import generate
from tianyi.models.wan21_fun_v11_1_3b_control_camera import infer

if __name__ == "__main__":
    os.environ["VIDEOX_ATTENTION_TYPE"] = "FLASH_ATTENTION"
    generate(Path(infer.__file__).with_name("config.json"))
