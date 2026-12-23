"""Run Juggernaut XL Lightning with the author's six-step preset on MetaX C500."""

from pathlib import Path

from tianyi.models.juggernaut_xl_lightning.infer import load_pipeline, run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
