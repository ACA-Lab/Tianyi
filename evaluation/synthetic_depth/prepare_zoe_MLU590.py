"""Pair the 15 A100 ZoeDepth conditions with their original captions and masks."""

import hashlib
import json
import os
from pathlib import Path

from evaluation.synthetic_depth.prepare import SCENES, prepare

# SHA-256 of the 15 PNG digests in scene order.
CONDITIONS_SHA256 = "6e2369ed157da56d730dd8f7a2f33afcb4cb6846d5077ae8766503e3f536435c"


def prepare_zoe(output, cache):
    digest = hashlib.sha256()
    images = {}
    for scene in json.loads(SCENES.read_text()):
        name = f"{scene['id']}_zoe_depth.png"
        images[name] = (cache / name).read_bytes()
        digest.update(hashlib.sha256(images[name]).digest())
    if digest.hexdigest() != CONDITIONS_SHA256:
        raise ValueError(f"ZoeDepth inputs in {cache} differ from the A100 benchmark")
    prepare(output, condition="zoe_depth", first_seed=1775)
    for name, data in images.items():
        (output / "conditions" / name).write_bytes(data)


if __name__ == "__main__":
    cache = Path(os.environ["HF_HOME"]) / "tianyi/synthetic_depth/conditions"
    prepare_zoe(Path("/outputs"), cache)
