"""Generate comic panels with Retro Comic Flux v2 on MetaX C500."""

from pathlib import Path

from diffusers import DEISMultistepScheduler

from tianyi.models.renderartist_flux_retro_comic import infer as reference
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = reference.load_pipeline(config)
    pipe.set_adapters(pipe.get_active_adapters(), adapter_weights=[0.8])
    pipe.scheduler = DEISMultistepScheduler.from_config(
        pipe.scheduler.config, prediction_type="flow_prediction", use_flow_sigmas=True
    )
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(reference.__file__).with_name("config.json"), __doc__)
