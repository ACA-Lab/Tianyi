"""Generate images with HugGAN StyleGAN Cat on MLU590."""

from pathlib import Path

from tianyi.models.huggan_stylegan_cat import infer
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    infer.main(Path(infer.__file__).with_name("config.json"), device="mlu:0")
