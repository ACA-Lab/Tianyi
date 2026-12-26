"""Generate an image with Creative Template for FLUX on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.flux_joint_attention import run

if __name__ == "__main__":
    run(Path(__file__).with_name("config.json"), __doc__, fuse_scale=True)
