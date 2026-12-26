"""Generate CIFAR-10 images with the published EMA DDPM on MLU590."""

from pathlib import Path

from tianyi.models.ddpm_ema_cifar10 import infer
from tianyi.platforms.MLU_590.ddpm_cifar10 import run

if __name__ == "__main__":
    run(Path(infer.__file__).with_name("config.json"))
