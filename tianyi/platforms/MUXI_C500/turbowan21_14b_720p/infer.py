"""Generate a 720p clip with TurboWan 2.1 14B on MetaX C500."""

from pathlib import Path

from tianyi.models.turbowan21_14b_720p import infer

if __name__ == "__main__":
    infer.run_cli(Path(infer.__file__).with_name("config.json"), __doc__)
