"""Generate images with SegMoE SD 4×2 v0 on MetaX C500."""

from pathlib import Path

from tianyi.models.segmoe_sd_4x2_v0 import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )
