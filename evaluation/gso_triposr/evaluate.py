"""Generate the 50 TripoSR GSO meshes and score the 44 registered references."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import gdown
import numpy as np
from PIL import Image

from evaluation.gso_geometry._dataset import GSO_SHA256, GSO_URL
from evaluation.gso_similarity import score_mesh
from tianyi.models.triposr.infer import export_mesh, foreground_on_gray, load_model


def prepare_input(rgb_bytes, depth_bytes):
    with Image.open(io.BytesIO(rgb_bytes)) as original:
        image = original.convert("RGB")
    with Image.open(io.BytesIO(depth_bytes)) as depth:
        alpha = (np.asarray(depth) > 0).astype(np.uint8) * 255
    image.putalpha(Image.fromarray(alpha))
    return foreground_on_gray(image)


def save_checked(path, data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected data for {path.name}")
    path.write_bytes(data)


def prepare(output):
    cache = Path.home() / ".cache/torch/gso"
    cache.mkdir(parents=True, exist_ok=True)
    filename = gdown.cached_download(
        GSO_URL,
        path=str(cache / "google_scanned_objects_renderings.zip"),
        hash="sha256:" + GSO_SHA256,
    )
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    with ZipFile(filename) as archive:
        for row in fixtures:
            key = row["object_key"]
            directory = output / key.rsplit("/", 1)[-1]
            directory.mkdir(parents=True, exist_ok=True)
            rgb = archive.read(f"{key}/rgb/000000.png")
            depth = archive.read(f"{key}/depth/000000.png")
            if any(
                hashlib.sha256(data).hexdigest() != row[field]
                for data, field in ((rgb, "rgb_sha256"), (depth, "depth_sha256"))
            ):
                raise ValueError(f"Unexpected view-zero RGB or depth for {key}")
            image = prepare_input(rgb, depth)
            encoded = io.BytesIO()
            image.save(encoded, format="PNG")
            save_checked(
                directory / "input.png", encoded.getvalue(), row["input_sha256"]
            )
            if "mesh_url" in row:
                reference = directory / "reference.obj"
                if not reference.exists():
                    with urlopen(row["mesh_url"], timeout=90) as stream:
                        save_checked(reference, stream.read(), row["mesh_sha256"])
            yield row, directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/gso_triposr"))
    output = parser.parse_args().output_dir
    fixtures = list(prepare(output))
    model = load_model()
    scores = []
    for row, directory in fixtures:
        mesh = directory / "mesh.obj"
        with Image.open(directory / "input.png") as image:
            export_mesh(model, image, mesh, row["seed"])
        result = {"object_key": row["object_key"], "seed": row["seed"]}
        if "gt_transform" in row:
            result.update(
                score_mesh(
                    mesh, directory / "reference.obj", np.asarray(row["gt_transform"])
                )
            )
        scores.append(result)
    values = [row["squared_chamfer"] for row in scores if "squared_chamfer" in row]
    metrics = {
        "metric": "GSO symmetric squared Chamfer",
        "value": float(np.mean(values)),
        "generation_count": len(scores),
        "score_count": len(values),
        "objects": scores,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
