"""Generate and score the first ten registered GSO cases for InstantMesh."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from evaluation.gso_registered_data import (
    FIXTURES,
    fetch_reference,
    rendering_archive,
    save_checked,
)
from evaluation.gso_similarity import score_mesh
from tianyi.models.instantmesh.infer import (
    export_mesh,
    generate_views,
    load_diffusion,
    load_reconstructor,
    load_sources,
)


def prepare(output):
    fixtures = [
        row for row in json.loads(FIXTURES.read_text()) if "gt_transform" in row
    ]
    with ZipFile(rendering_archive()) as archive:
        for row in fixtures[:10]:
            key = row["object_key"]
            directory = output / key.rsplit("/", 1)[-1]
            directory.mkdir(parents=True, exist_ok=True)
            rgb = archive.read(f"{key}/rgb/000000.png")
            save_checked(directory / "input.png", rgb, row["rgb_sha256"])
            fetch_reference(row, directory)
            yield row, directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/gso_instantmesh")
    )
    output = parser.parse_args().output_dir
    fixtures = list(prepare(output))
    sources = load_sources()
    diffusion = load_diffusion(sources)
    for row, directory in fixtures:
        with Image.open(directory / "input.png") as image:
            views = generate_views(diffusion, image, row["seed"], steps=8)
        views.save(directory / "views.png")
    del diffusion
    torch.cuda.empty_cache()
    reconstructor = load_reconstructor(sources)
    scores = []
    for row, directory in fixtures:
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
