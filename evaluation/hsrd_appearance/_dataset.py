"""Prepare the two frozen HSR0027 images from Digital Reality Lab's HSRD-100."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image


def project_front(mesh, texture):
    """Project the textured LOD2 triangles from +Y onto the archived XZ plane."""
    vertices, uvs, faces = [], [], []
    for line in mesh:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == b"v":
            vertices.append([float(x) for x in fields[1:4]])
        elif fields[0] == b"vt":
            uvs.append([float(x) for x in fields[1:3]])
        elif fields[0] == b"f":
            faces.append(
                [[int(x) - 1 for x in ref.split(b"/")[:2]] for ref in fields[1:4]]
            )

    coords, uvs = np.asarray(vertices), np.asarray(uvs)
    texture = np.asarray(Image.open(texture).convert("RGB"))
    size = 1024
    frame = np.full((size, size, 3), 255, np.uint8)
    depth = np.full((size, size), np.inf, np.float32)
    extent = np.ptp(coords, axis=0)
    center = (coords.min(0) + coords.max(0)) / 2
    scale = min(size * 0.78 / extent[0], size * 0.78 / extent[2])
    pixel_x = (coords[:, 0] - center[0]) * scale + size / 2
    pixel_y = size / 2 - (coords[:, 2] - center[2]) * scale

    for indices in np.asarray(faces):
        vertex_ids, uv_ids = indices.T
        x, y = pixel_x[vertex_ids], pixel_y[vertex_ids]
        x0, x1 = max(0, int(np.floor(x.min()))), min(size - 1, int(np.ceil(x.max())))
        y0, y1 = max(0, int(np.floor(y.min()))), min(size - 1, int(np.ceil(y.max())))
        denominator = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if x1 < x0 or y1 < y0 or abs(denominator) < 1e-8:
            continue
        yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
        a = ((y[1] - y[2]) * (xx - x[2]) + (x[2] - x[1]) * (yy - y[2])) / denominator
        b = ((y[2] - y[0]) * (xx - x[2]) + (x[0] - x[2]) * (yy - y[2])) / denominator
        c = 1 - a - b
        inside = (a >= -1e-5) & (b >= -1e-5) & (c >= -1e-5)
        z = coords[vertex_ids, 1]
        distance = -(a * z[0] + b * z[1] + c * z[2])
        region = np.s_[y0 : y1 + 1, x0 : x1 + 1]
        visible = inside & (distance < depth[region])
        if not visible.any():
            continue
        u, v = uvs[uv_ids].T
        u = a * u[0] + b * u[1] + c * u[2]
        v = a * v[0] + b * v[1] + c * v[2]
        h, w = texture.shape[:2]
        tx = np.clip(np.rint(u * (w - 1)).astype(int), 0, w - 1)
        ty = np.clip(np.rint((1 - v) * (h - 1)).astype(int), 0, h - 1)
        frame[region][visible] = texture[ty, tx][visible]
        depth[region][visible] = distance[visible]
    return Image.fromarray(frame)


def prepare(output):
    spec = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    hub = dict(repo_id=spec["dataset"], revision=spec["revision"], repo_type="dataset")
    image, reference = spec["image"], spec["reference"]
    with ZipFile(hf_hub_download(**hub, filename=image["source_zip"])) as archive:
        with (
            archive.open(image["obj"]) as mesh,
            archive.open(image["texture"]) as texture,
        ):
            frame = project_front(mesh, texture)
    encoded = BytesIO()
    frame.save(encoded, format="PNG")
    with ZipFile(hf_hub_download(**hub, filename=reference["source_zip"])) as archive:
        reference_bytes = archive.read(reference["filename"])
    output.mkdir(parents=True, exist_ok=True)
    for item, data in [(image, encoded.getvalue()), (reference, reference_bytes)]:
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(
                f"Prepared {item['filename']} differs from the archived HSRD input"
            )
        (output / item["filename"]).write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/inputs"))
    prepare(parser.parse_args().output_dir)
