"""Generate images with Ideogram 4 Unconditional LoRA."""

from pathlib import Path

from tianyi.models.ideogram4_lora import attach_adapter
from tianyi.models.ideogram4_native import run_cli


def configure(pipe, config, sampling):
    pipe.unconditional_transformer.load_state_dict(
        pipe.conditional_transformer.state_dict(), strict=True
    )
    attach_adapter(pipe.unconditional_transformer, config["adapter"], pipe.dtype)


if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"), __doc__, configure)
