"""Download the selected GSO meshes and convert each scene to HDF5."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from urllib.parse import quote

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

HERE = Path(__file__).resolve().parent
TEMPLATES = Path("/opt/tianyi/renderformer/examples/templates")
GSO = "https://fuel.gazebosim.org/1.0/GoogleResearch/models/"


def material(diffuse, specular, roughness, *, emissive=None, smooth=True):
    return MaterialConfig(diffuse, specular, roughness, emissive or [0, 0, 0], smooth)


def build_scene(row, mesh):
    background = {
        "background_0": ("plane.obj", [0.4, 0.4, 0.4]),
        "background_1": ("wall0.obj", [0.8, 0.8, 0.8]),
        "background_2": ("wall1.obj", [0, 0.5, 0]),
        "background_3": ("wall2.obj", [0.5, 0, 0]),
    }
    objects = {
        name: ObjectConfig(
            str(TEMPLATES / "backgrounds" / file),
            material(color, [0.01] * 3, 0.99),
            TransformConfig([0, 0, 0], [0, 0, 0], [0.5] * 3, False),
        )
        for name, (file, color) in background.items()
    }
    objects["gso_object"] = ObjectConfig(
        str(mesh),
        material(row["diffuse"], row["specular"], row["roughness"]),
        TransformConfig([0, 0, 0], [0, 0, 0], [1] * 3, True),
    )
    objects["light_0"] = ObjectConfig(
        str(TEMPLATES / "lighting/tri.obj"),
        material(
            [1] * 3, [0] * 3, 1.0, emissive=[row["light_emission"]] * 3, smooth=False
        ),
        TransformConfig(row["light_position"], [0, 0, 0], [2.5] * 3, False),
    )
    camera = CameraConfig(
        row["camera_position"], [0, 0, 0], [0, 0, 1], row["fov_degrees"]
    )
    return SceneConfig(f"M001265-GSO-{row['sample_id']}", "1.0", objects, [camera])


def prepare(output):
    fixtures = json.loads((HERE / "scenes.json").read_text())
    for row in fixtures:
        sample = row["sample_id"]
        work = output / sample
        work.mkdir(parents=True, exist_ok=True)
        mesh = work / "model.obj"
        url = GSO + quote(row["gso_external_id"], safe="") + "/1/files/meshes/model.obj"
        fetch_reference(mesh, url, row["mesh_sha256"])
        scene = build_scene(row, mesh)
        # The author converter writes each transformed mesh in the split folder.
        (work / "scene.json").write_text(json.dumps(asdict(scene)))
        for spec in scene.objects.values():
            spec.mesh_path = os.path.relpath(spec.mesh_path, work)
        converted = str(work / "combined.obj")
        generate_scene_mesh(scene, converted, str(work))
        save_to_h5(scene, converted, str(output / f"{sample}.h5"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
