"""Generate images with Ideogram 4 Unconditional LoRA on MLU590."""

from pathlib import Path

from tianyi.models.ideogram_4_unconditional_lora import infer
from tianyi.platforms.MLU_590.ideogram4_lora import run

if __name__ == "__main__":
    run(Path(infer.__file__).with_name("config.json"), __doc__, infer.configure)
