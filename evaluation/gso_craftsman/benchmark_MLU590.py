import argparse
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np

from evaluation.gso_registered_data import FIXTURES, fetch_reference, prepare_rgb
from evaluation.gso_similarity import score_mesh
from tianyi.platforms.MLU_590.craftsman.infer import load_pipeline, reconstruct


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate CraftsMan on the frozen 30-image GSO subset."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    fixtures = json.loads(FIXTURES.read_text(encoding="utf-8"))
    subset = fixtures[::2][:25] + fixtures[1::2][:5]
    pipeline = load_pipeline()
    rows = []
    cache = Path(os.environ["HF_HOME"]) / "gso"
    for fixture, directory in prepare_rgb(args.output_dir, subset, cache=cache):
        output = directory / "mesh.obj"
        reconstruct(pipeline, directory / "input.png", output)
        row = {"id": fixture["object_key"]}
        if "gt_transform" in fixture:
            reference = fetch_reference(fixture, directory)
            row.update(
                score_mesh(output, reference, np.asarray(fixture["gt_transform"]))
            )
        rows.append(row)
    scores = [row["squared_chamfer"] for row in rows if "squared_chamfer" in row]
    report = {
        "mean_squared_chamfer": mean(scores),
        "generated_count": len(rows),
        "scored_count": len(scores),
        "results": rows,
    }
    result = json.dumps(report, indent=2, allow_nan=False)
    (args.output_dir / "metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
