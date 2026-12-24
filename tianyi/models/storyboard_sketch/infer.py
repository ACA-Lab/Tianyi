"""Run Storyboard Sketch on a CUDA GPU."""

from pathlib import Path

from tianyi.models.diffusion_lora import load_pipeline
from tianyi.models.text_to_image import run_cli


def load_storyboard(config):
    pipe = load_pipeline(config)
    pipe.set_adapters(
        pipe.get_active_adapters(), adapter_weights=[config["lora_scale"]]
    )
    return pipe


def main():
    run_cli(load_storyboard, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
