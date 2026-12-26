"""Measure bidirectional Chamfer-L1 on a single reconstructed character."""

import json
from pathlib import Path

from evaluation.character_gen.evaluate import SEED, prepare, read_mesh, score
from tianyi.platforms.MLU_590.character_gen.infer import character_gen

if __name__ == "__main__":
    output = Path("/outputs")
    reference, image = prepare(output)
    mesh = character_gen().generate(
        image, output / "geometry", seed=SEED, steps=20, device="mlu"
    )
    metrics = json.dumps(score(reference, read_mesh(mesh)), indent=2)
    (output / "metrics.json").write_text(metrics + "\n")
    print(metrics)
