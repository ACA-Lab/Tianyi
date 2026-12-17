"""Generate images with Animation2K on MetaX C500."""

from pathlib import Path

from tianyi.models.nerijs_flux_animation2k import infer


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    pipe.set_adapters(pipe.get_active_adapters(), adapter_weights=[1.2])
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
