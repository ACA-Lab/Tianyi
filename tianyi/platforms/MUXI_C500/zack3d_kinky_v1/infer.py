"""Generate images with Zack3D Kinky v1 on MetaX C500."""

from pathlib import Path

from tianyi.models.zack3d_kinky_v1 import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )
