"""Generate images with lexa862 FLUX LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.lexa862_flux_lora import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )
