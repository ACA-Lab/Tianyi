"""Generate images with Diffusion Aurora 256 on MLU590."""

from pathlib import Path

from tianyi.models.diffusion_aurora_256 import infer
from tianyi.models.unconditional_ddpm import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    run_cli(Path(infer.__file__).with_name("config.json"), device="mlu:0")
