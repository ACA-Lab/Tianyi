"""Generate images with Azzy on MetaX C500."""

from pathlib import Path

from tianyi.models.azzy import infer


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    pipe.text_encoder.set_attn_implementation("eager")
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
