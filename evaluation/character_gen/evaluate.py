"""Score CharacterGen geometry on the OpenGameArt low-poly character."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

DATA_URL = "https://opengameart.org/sites/default/files/gal.zip"
DATA_SHA256 = "4c9fd45357c2eb168204f1ac1c2178b3de216ada6f2477005fcf89513549c52c"
ROTATION = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
POINTS = 20_000
SEED = 42


def read_mesh(path):
    vertices, texcoords, faces = [], [], []
    for line in path.read_text().splitlines():
        kind, *values = line.split() or [""]
        if kind == "v":
            vertices.append([float(value) for value in values[:3]])
        elif kind == "vt":
            texcoords.append([float(value) for value in values[:2]])
        elif kind == "f":
            corners = [corner.split("/") for corner in values]
            face = [
                (int(c[0]) - 1, int(c[1] or 0) - 1 if len(c) > 1 else -1)
                for c in corners
            ]
            faces.extend(
                (face[0], face[i], face[i + 1]) for i in range(1, len(face) - 1)
            )
    return np.asarray(vertices), np.asarray(texcoords), np.asarray(faces)


def render_reference(mesh, texture, output):
    vertices, uvs, faces = mesh
    size = 768
    projected = vertices[:, [2, 1]]
    minimum, maximum = projected.min(axis=0), projected.max(axis=0)
    center = (minimum + maximum) / 2
    scale = size * 0.84 / max(maximum - minimum)
    screen = (projected - center) * scale * [1, -1] + size / 2
    with Image.open(texture) as image:
        rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    canvas[..., :3] = 255
    z_buffer = np.full((size, size), -np.inf)
    for triangle in faces:
        indices, tex_indices = triangle.T
        triangle_vertices = vertices[indices]
        xy = screen[indices]
        depth = triangle_vertices[:, 0]
        x0, y0 = np.maximum(0, np.floor(xy.min(axis=0)).astype(int))
        x1, y1 = np.minimum(size - 1, np.ceil(xy.max(axis=0)).astype(int))
        yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
        x, y = xy.T
        ax, ay = x[0] - x[2], y[0] - y[2]
        bx, by = x[1] - x[2], y[1] - y[2]
        area = by * ax - bx * ay
        if abs(area) < 1e-8:
            continue
        a = (by * (xx - x[2]) - bx * (yy - y[2])) / area
        b = (-ay * (xx - x[2]) + ax * (yy - y[2])) / area
        c = 1 - a - b
        depth_map = a * depth[0] + b * depth[1] + c * depth[2]
        old_depth = z_buffer[y0 : y1 + 1, x0 : x1 + 1]
        inside = (a >= -1e-5) & (b >= -1e-5) & (c >= -1e-5)
        mask = inside & (depth_map > old_depth + 1e-8)
        u, v = uvs[tex_indices].T
        col = np.clip(
            ((a * u[0] + b * u[1] + c * u[2]) * (width - 1)).astype(int), 0, width - 1
        )
        row = np.clip(
            ((1 - (a * v[0] + b * v[1] + c * v[2])) * (height - 1)).astype(int),
            0,
            height - 1,
        )
        normal = np.cross(
            triangle_vertices[1] - triangle_vertices[0],
            triangle_vertices[2] - triangle_vertices[0],
        )
        light = 0.78 + 0.22 * (abs(normal[2]) / np.linalg.norm(normal))
        pixels = canvas[y0 : y1 + 1, x0 : x1 + 1]
        pixels[mask, :3] = (rgb[row, col][mask] * light).astype(np.uint8)
        pixels[mask, 3] = 255
        old_depth[mask] = depth_map[mask]
    Image.fromarray(canvas).save(output)


def sample_surface(vertices, face_indices, rng):
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    height = upper[2] - lower[2]
    if not height > 0:
        raise ValueError("Mesh height must be positive")
    vertices = (vertices - (lower + upper) / 2) / height
    triangles = vertices[face_indices]
    area = 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    valid = np.isfinite(area) & (area > 1e-15)
    triangles, area = triangles[valid], area[valid]
    picked = rng.choice(len(triangles), size=POINTS, replace=True, p=area / area.sum())
    a, b, c = triangles[picked].transpose(1, 0, 2)
    radius = np.sqrt(rng.random((POINTS, 1)))
    along = rng.random((POINTS, 1))
    return (1 - radius) * a + radius * (1 - along) * b + radius * along * c


def score(reference, prediction):
    ref_vertices, _, ref_faces = reference
    pred_vertices, _, pred_faces = prediction
    rng = np.random.default_rng(SEED)
    ref = sample_surface(ref_vertices @ ROTATION.T, ref_faces[..., 0], rng)
    pred = sample_surface(pred_vertices, pred_faces[..., 0], rng)
    forward = cKDTree(pred).query(ref, workers=-1)[0]
    backward = cKDTree(ref).query(pred, workers=-1)[0]
    result = {
        "chamfer_l1_mean": float((forward.mean() + backward.mean()) / 2),
        "reference_to_prediction": float(forward.mean()),
        "prediction_to_reference": float(backward.mean()),
        "surface_samples_per_mesh": POINTS,
        "seed": SEED,
        "f_score": {},
    }
    for threshold in (0.01, 0.025, 0.05):
        precision = float(np.mean(backward <= threshold))
        recall = float(np.mean(forward <= threshold))
        result["f_score"][str(threshold)] = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
    return result


def prepare(output):
    package = output / "gal.zip"
    if not package.is_file():
        urlretrieve(DATA_URL, package)
    if sha256(package.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("OpenGameArt archive does not match the evaluation input")
    source = "lowpolyGirl"
    obj = output / "low_poly_girl.obj"
    texture = output / "texAtlas.png"
    with ZipFile(package) as archive:
        obj.write_bytes(archive.read(f"{source}/{obj.name}"))
        texture.write_bytes(archive.read(f"{source}/{texture.name}"))
    reference = read_mesh(obj)
    image = output / "front.png"
    render_reference(reference, texture, image)
    return reference, image


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, help="Score an existing OBJ")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    reference, image = prepare(output)
    prediction = args.prediction
    if prediction is None:
        from tianyi.models.character_gen.infer import generate

        prediction = generate(
            image, output / "geometry", seed=SEED, steps=20, device=device
        )
    result = json.dumps(score(reference, read_mesh(prediction)), indent=2)
    (output / "metrics.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
