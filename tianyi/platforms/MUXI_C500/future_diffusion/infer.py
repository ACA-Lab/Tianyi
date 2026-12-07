"""Run Future Diffusion on MetaX C500."""

from pathlib import Path

from tianyi.models.future_diffusion import infer
from tianyi.platforms.MUXI_C500._clip_batch import duplicate_single_clip_input


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    duplicate_single_clip_input(pipe.text_encoder)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
