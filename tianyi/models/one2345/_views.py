"""Isolate the multiview model's CUDA allocations from mesh reconstruction."""

import sys
from pathlib import Path

from tianyi.models.one2345.infer import generate_views

if __name__ == "__main__":
    image, output, seed, checkpoints = sys.argv[1:]
    generate_views(Path(image), Path(output), int(seed), Path(checkpoints))
