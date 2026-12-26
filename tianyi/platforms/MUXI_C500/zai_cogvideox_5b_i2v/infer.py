"""Animate an image with Zai CogVideoX-5B on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.zai_cogvideox_5b_i2v import infer

if __name__ == "__main__":
    infer.run_cli(
        partial(
            infer.load_pipeline, pipeline_class=infer.CogVideoXImageToVideoPipeline
        ),
        Path(infer.__file__).with_name("config.json"),
        image_conditioned=True,
    )
