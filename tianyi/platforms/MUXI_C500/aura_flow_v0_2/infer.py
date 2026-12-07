"""Generate images with AuraFlow v0.2 on MetaX C500."""

from pathlib import Path

from tianyi.models.aura_flow_v0_2 import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )
