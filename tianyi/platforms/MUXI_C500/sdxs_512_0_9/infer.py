"""Generate 512 × 512 images with SDXS v0.9 on MetaX C500."""

from pathlib import Path

from tianyi.models.sdxs_512_0_9 import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )
