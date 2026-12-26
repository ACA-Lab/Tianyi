"""Generate painterly images with Timeless Diffusion on MetaX C500."""

from pathlib import Path

from tianyi.models.timeless_diffusion import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )
