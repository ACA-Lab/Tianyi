"""Generate an image from a depth map with FLUX.1 Depth [dev] on MetaX C500."""

from pathlib import Path

from tianyi.models.flux_1_depth_dev import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline,
        infer.generate,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
