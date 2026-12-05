"""Generate and score OmniVGGT depth maps inside the MLU590 image."""

from pathlib import Path

from tianyi.platforms.MLU_590.omnivggt import infer

from .score import run

if __name__ == "__main__":
    run(infer, Path("/outputs"))
