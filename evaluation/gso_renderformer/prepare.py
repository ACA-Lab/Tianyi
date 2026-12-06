"""Build the 100 frozen GSO Cornell-box scenes with the official converter."""

import json
import math
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from urllib.parse import quote

import h5py
from scene_config import (
    CameraConfig,
    MaterialConfig,
    ObjectConfig,
    SceneConfig,
    TransformConfig,
)
from scene_mesh import generate_scene_mesh
from to_h5 import save_to_h5

from evaluation.gso_reference_mesh import fetch_reference

FIXTURES = Path(__file__).with_name("fixtures.json")
SOURCE = Path("/opt/tianyi/renderformer")


def material(diffuse, specular, roughness, *, emission=0.0, smooth=True):
    return MaterialConfig(
        diffuse=list(diffuse),
        specular=list(specular),
        roughness=roughness,
        emissive=[emission] * 3,
        smooth_shading=smooth,
    )


def transform(scale=1.0, translation=(0, 0, 0), *, normalize=False):
    return TransformConfig(list(translation), [0, 0, 0], [scale] * 3, normalize)


def scene(position, mesh):
    rng = random.Random(42 + position)
    diffuse = [round(rng.uniform(0.2, 0.8), 6) for _ in range(3)]
    roughness = round(math.exp(rng.uniform(math.log(0.1), math.log(0.95))), 6)
    azimuth = math.radians(rng.uniform(-25.0, 25.0))
    elevation = math.radians(rng.uniform(-8.0, 8.0))
    camera = [
        round(2.0 * math.sin(azimuth) * math.cos(elevation), 6),
        round(-2.0 * math.cos(azimuth) * math.cos(elevation), 6),
        round(2.0 * math.sin(elevation), 6),
    ]
    fov = round(rng.uniform(30.0, 60.0), 6)
    light = [round(rng.uniform(-0.25, 0.25), 6) for _ in range(2)]
    light.append(round(rng.uniform(1.8, 2.4), 6))
    power = round(rng.uniform(2500.0, 5000.0), 6)

    objects = {}
    backgrounds = (
        ("plane", (0.4, 0.4, 0.4)),
        ("wall0", (0.8, 0.8, 0.8)),
        ("wall1", (0, 0.5, 0)),
        ("wall2", (0.5, 0, 0)),
    )
    for index, (name, color) in enumerate(backgrounds):
        objects[f"background_{index}"] = ObjectConfig(
            mesh_path=str(SOURCE / "examples/templates/backgrounds" / f"{name}.obj"),
            transform=transform(0.5),
            material=material(color, [0.01] * 3, 0.99),
        )
    objects["gso_object"] = ObjectConfig(
        mesh_path=str(mesh),
        transform=transform(normalize=True),
        material=material(diffuse, [0.04] * 3, roughness),
    )
    objects["light_0"] = ObjectConfig(
        mesh_path=str(SOURCE / "examples/templates/lighting/tri.obj"),
        transform=transform(2.5, light),
        material=material([1] * 3, [0] * 3, 1.0, emission=power, smooth=False),
    )
    return SceneConfig(
        f"M001265-GSO-{position:04d}",
        "1.0",
        objects,
        [CameraConfig(position=camera, look_at=[0, 0, 0], up=[0, 0, 1], fov=fov)],
    )


def prepare(root):
    fixtures = json.loads(FIXTURES.read_text())
    raw = root / "meshes"
    raw.mkdir(parents=True, exist_ok=True)

    def download(item):
        position, row = item
        fetch_reference(
            raw / f"{position:04d}.obj",
            quote(row["mesh_url"], safe=":/%"),
            row["mesh_sha256"],
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(download, enumerate(fixtures)))

    requests = []
    for position in range(len(fixtures)):
        sample = f"{position:04d}"
        config = scene(position, raw / f"{sample}.obj")
        folder = root / "scenes" / sample
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "scene.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
        mesh = folder / "combined.obj"
        inputs = folder / "scene.h5"
        generate_scene_mesh(config, str(mesh), "")
        save_to_h5(config, str(mesh), str(inputs))
        with h5py.File(inputs, "r") as prepared:
            if prepared["triangles"].shape[0] > 4096:
                raise ValueError(
                    f"Scene {sample} exceeds the RenderFormer triangle limit"
                )
        requests.append(
            {
                "input": str(inputs),
                "output": str(root / "predictions" / f"{sample}.npy"),
            }
        )
    (root / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in requests)
    )


if __name__ == "__main__":
    prepare(Path("/outputs"))
