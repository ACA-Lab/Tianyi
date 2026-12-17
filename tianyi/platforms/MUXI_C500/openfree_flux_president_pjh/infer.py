"""Generate images with the President PJH FLUX LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.openfree_flux_president_pjh import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )
