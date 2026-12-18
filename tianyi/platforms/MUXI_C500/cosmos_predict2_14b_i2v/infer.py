"""Animate an image with Cosmos Predict2 14B on MetaX C500."""

from pathlib import Path

from tianyi.models.cosmos_predict2_14b_i2v import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.Cosmos14BPipeline,
        infer.place_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
