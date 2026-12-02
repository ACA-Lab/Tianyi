"""Generate images with AuraFlow v0.2."""

from pathlib import Path

from tianyi.models.aura_flow_pipeline import load_components
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = load_components(config)
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
