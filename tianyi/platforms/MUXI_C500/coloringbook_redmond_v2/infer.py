"""Generate coloring book illustrations with ColoringBookRedmond V2 on MetaX C500."""

from pathlib import Path

from peft.tuners.lora import model as lora

from tianyi.models.coloringbook_redmond_v2 import infer

from .sampling import install_noise, install_scheduler


def load_pipeline(config):
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    pipe = infer.load_pipeline(config)
    install_scheduler(pipe.scheduler)
    install_noise(pipe)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
