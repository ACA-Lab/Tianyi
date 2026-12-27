"""Generate and score the first ten registered GSO cases for InstantMesh."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluation.gso_registered_data import prepare_registered_rgb
from evaluation.gso_similarity import score_mesh
from tianyi.models.instantmesh.infer import (
    export_mesh,
    generate_views,
    load_diffusion,
    load_reconstructor,
    load_sources,
)


def main(*, device="cuda", view_generator=generate_views):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/gso_instantmesh")
    )
    output = parser.parse_args().output_dir
    fixtures = list(prepare_registered_rgb(output, count=10))
    sources = load_sources()
    diffusion = load_diffusion(sources, device=device)
    for _, row, directory in fixtures:
        with Image.open(directory / "input.png") as image:
            views = view_generator(diffusion, image, row["seed"], steps=8)
        views.save(directory / "views.png")
    del diffusion
    torch.get_device_module(torch.device(device)).empty_cache()
    reconstructor = load_reconstructor(sources, device=device)
    scores = []
    for _, row, directory in fixtures:
        mesh = directory / "mesh.obj"
        with Image.open(directory / "views.png") as views:
            export_mesh(reconstructor, views, mesh)
        result = score_mesh(
            mesh, directory / "reference.obj", np.asarray(row["gt_transform"])
        )
        scores.append({"object_key": row["object_key"], "seed": row["seed"], **result})
    metrics = {
        "metric": "GSO symmetric squared Chamfer",
        "value": float(np.mean([row["squared_chamfer"] for row in scores])),
        "score_count": len(scores),
        "objects": scores,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
