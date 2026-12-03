"""Generate images with Ideogram 4 Arcane Style LoRA."""

from pathlib import Path

from tianyi.models.ideogram4_lora import attach_adapter
from tianyi.models.ideogram4_native import run_cli


def configure(pipe, config, sampling):
    attach_adapter(pipe.conditional_transformer, config["adapter"], pipe.dtype)


if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"), __doc__, configure)
