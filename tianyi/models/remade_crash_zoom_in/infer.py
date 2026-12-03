"""Animate an image with Remade Crash Zoom In."""

from pathlib import Path

from tianyi.models.remade_wan_i2v import run_adapter

if __name__ == "__main__":
    run_adapter(Path(__file__).resolve().parent, __doc__)
