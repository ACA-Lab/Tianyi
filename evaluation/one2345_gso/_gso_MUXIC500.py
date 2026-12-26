"""Evaluate One-2-3-45 on the three registered GSO meshes on MetaX C500."""

import json
from pathlib import Path

import numpy as np

from evaluation.gso_registered_data import prepare_registered_rgb
from evaluation.one2345_gso.evaluate import score_mesh
from tianyi.platforms.MUXI_C500.one2345.infer import generate


def main():
    output = Path("/outputs/one2345_gso")
    rows = []
    for index, fixture, directory in prepare_registered_rgb(output, 3):
        seed = 42 + index
        generate(directory / "input.png", directory, seed)
        scores = score_mesh(
            directory / "mesh.ply",
            directory / "reference.obj",
            np.asarray(fixture["gt_transform"]),
        )
        rows.append({"object_key": fixture["object_key"], "seed": seed, **scores})

    result = {
        "sample_count": len(rows),
        "mean_chamfer_l1": float(np.mean([row["chamfer_l1"] for row in rows])),
        "results": rows,
    }
    (output / "metrics.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
