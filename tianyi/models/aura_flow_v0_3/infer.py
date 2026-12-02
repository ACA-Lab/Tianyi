"""Generate images with AuraFlow v0.3."""

from pathlib import Path

from tianyi.models.aura_flow_pipeline import load_components
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = load_components(config)
    return pipe.to("cuda:0")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
