"""Generate images with the original AuraFlow on one MetaX C500."""

from pathlib import Path

from diffusers import FlowMatchEulerDiscreteScheduler

from tianyi.models.aura_flow import infer


def load_pipeline(config):
    pipe = infer.load_components(config)
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(config["scheduler"])
    return pipe.to("cuda:0")


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
