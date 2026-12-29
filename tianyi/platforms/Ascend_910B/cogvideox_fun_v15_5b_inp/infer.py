from pathlib import Path

from tianyi.models.cogvideox_fun_v15_5b_inp import infer
from tianyi.platforms.Ascend_910B.cogvideox_fun import generate

if __name__ == "__main__":
    generate(Path(infer.__file__).with_name("config.json"), image_conditioned=False)
