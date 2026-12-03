"""Compare VFusion3D meshes with the five registered GSO reference scans."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import gdown
import numpy as np
import requests

from evaluation.gso_geometry._dataset import GSO_SHA256, GSO_URL
from evaluation.gso_tableware.score import chamfer
from tianyi.models.vfusion3d.infer import export_mesh, load_model

ROOT = Path(__file__).resolve().parents[2]


def prepare(output):
    cache = Path.home() / ".cache/torch/gso"
    cache.mkdir(parents=True, exist_ok=True)
    archive_path = gdown.cached_download(
        GSO_URL,
        path=str(cache / "google_scanned_objects_renderings.zip"),
        hash="sha256:" + GSO_SHA256,
    )
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    with ZipFile(archive_path) as archive:
        for fixture in fixtures:
            folder = output / fixture["object_key"].rsplit("/", 1)[-1]
            folder.mkdir(parents=True, exist_ok=True)
            image = folder / "input.png"
            image.write_bytes(archive.read(f"{fixture['object_key']}/rgb/000000.png"))
            reference = folder / "reference.obj"
            if not reference.is_file():
                with requests.get(fixture["mesh_url"], timeout=90) as response:
                    response.raise_for_status()
                    if (
                        hashlib.sha256(response.content).hexdigest()
                        != fixture["mesh_sha256"]
                    ):
                        raise ValueError(
                            f"Mesh content differs for {fixture['object_key']}"
                        )
                    reference.write_bytes(response.content)
            yield fixture, image, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = ROOT / "tianyi" / "models" / args.model / "config.json"
    fixtures = list(prepare(args.output_dir))
    model = load_model(config)
    scores = []
    for fixture, image, reference in fixtures:
        mesh = image.with_name("mesh.obj")
        export_mesh(model, image, mesh, fixture["seed"])
        result = chamfer(mesh, reference, np.asarray(fixture["gt_transform"]))
        scores.append(
            {"object_key": fixture["object_key"], "seed": fixture["seed"], **result}
        )
    metrics = {
        "metric": "GSO5 bbox-normalized rigid-ICP symmetric Euclidean Chamfer-L1",
        "value": float(np.mean([row["chamfer"] for row in scores])),
        "objects": scores,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
