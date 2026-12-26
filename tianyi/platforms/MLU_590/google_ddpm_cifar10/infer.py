"""Generate images with the Google CIFAR-10 DDPM on MLU590."""

from pathlib import Path

from tianyi.models.google_ddpm_cifar10 import infer
from tianyi.platforms.MLU_590.ddpm_cifar10 import run

if __name__ == "__main__":
    run(Path(infer.__file__).with_name("config.json"))
