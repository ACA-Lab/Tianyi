"""Generate images with the Diffusers CIFAR-10 DDPM demo on MLU590."""

from pathlib import Path

from tianyi.models.ddpm_cifar10_demo import infer
from tianyi.platforms.MLU_590.ddpm_cifar10 import load_demo_pipeline, run

if __name__ == "__main__":
    run(Path(infer.__file__).with_name("config.json"), load_pipeline=load_demo_pipeline)
