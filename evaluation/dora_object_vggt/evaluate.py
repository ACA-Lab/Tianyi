"""Render the five Dora meshes and score ObjectVGGT relative camera rotation."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

AZIMUTHS = (0, 90, 180, 270)
CAMERA_AXES = np.diag([1, -1, -1, 1])


def camera_pose(azimuth):
    azimuth, elevation = np.deg2rad([azimuth, 20])
    eye = 3 * np.array(
        [
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
            np.cos(elevation) * np.cos(azimuth),
        ]
    )
    forward = -eye / np.linalg.norm(eye)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, up, -forward], axis=1)
    pose[:3, 3] = eye
    return pose


def render(mesh_path, renderer):
    import pyrender
    import trimesh
    from PIL import Image

    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    low, high = mesh.bounds
    mesh.vertices = (mesh.vertices - (low + high) / 2) * (1.7 / (high - low).max())
    color = np.tile(
        np.array([190, 190, 190, 255], dtype=np.uint8), (len(mesh.vertices), 1)
    )
    mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=color)
    scene = pyrender.Scene(bg_color=[255, 255, 255, 0], ambient_light=[0.4, 0.4, 0.4])
    scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=True))
    scene.add(
        pyrender.DirectionalLight(color=np.ones(3), intensity=2.0), pose=np.eye(4)
    )
    camera = pyrender.PerspectiveCamera(yfov=np.deg2rad(45))
    images, poses = [], []
    for index, azimuth in enumerate(AZIMUTHS):
        pose = camera_pose(azimuth)
        node = scene.add(camera, pose=pose)
        rgba, depth = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
        scene.remove_node(node)
        if np.count_nonzero(depth) <= 500 or not np.isfinite(depth).all():
            raise ValueError(f"Invalid render for {mesh_path}, view {azimuth}.")
        path = mesh_path.with_name(f"{index:02d}.png")
        Image.fromarray(rgba).save(path)
        images.append(str(path))
        poses.append((pose @ CAMERA_AXES).tolist())
    mesh_path.with_name("cameras.json").write_text(json.dumps(poses, indent=2) + "\n")
    return images


def prepare(work_dir):
    import pyrender

    from evaluation.dora_triposf.data import prepare as download_meshes

    requests = []
    renderer = pyrender.OffscreenRenderer(512, 512)
    try:
        for _, mesh in download_meshes(work_dir):
            requests.append(
                {
                    "images": render(mesh, renderer),
                    "output": str(mesh.with_name("prediction.npz")),
                }
            )
    finally:
        renderer.delete()
    (work_dir / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")


def relative_errors(extrinsic, target):
    world_to_camera = np.tile(np.eye(4), (len(AZIMUTHS), 1, 1))
    world_to_camera[:, :3, :] = extrinsic.reshape(len(AZIMUTHS), 3, 4)
    predicted = np.linalg.inv(world_to_camera)
    rows = []
    for first, second in combinations(range(len(AZIMUTHS)), 2):
        pr = (np.linalg.inv(predicted[first]) @ predicted[second])[:3, :3]
        gt = (np.linalg.inv(target[first]) @ target[second])[:3, :3]
        cosine = np.clip((np.trace(pr.T @ gt) - 1) / 2, -1, 1)
        rows.append(
            {
                "views": [first, second],
                "relative_rotation_error_degrees": float(np.degrees(np.arccos(cosine))),
            }
        )
    return rows


def summarize(rows):
    errors = np.asarray([row["relative_rotation_error_degrees"] for row in rows])
    if len(errors) != 30 or not np.isfinite(errors).all():
        raise ValueError("The Dora-5 evaluation requires 30 finite rotation errors.")
    return {
        "rotation_accuracy_15_degrees": float(np.mean(errors < 15)),
        "mean_rre_degrees": float(errors.mean()),
        "median_rre_degrees": float(np.median(errors)),
        "pairs": len(rows),
        "per_pair": rows,
    }


def score(work_dir):
    requests = json.loads((work_dir / "requests.json").read_text())
    rows = []
    for position, request in enumerate(requests):
        output = Path(request["output"])
        target = np.asarray(json.loads(output.with_name("cameras.json").read_text()))
        with np.load(output) as prediction:
            pairs = relative_errors(prediction["extrinsic"], target)
        rows.extend({"position": position, **row} for row in pairs)
    result = summarize(rows)
    (work_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "per_pair"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "score"])
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.work_dir)
    else:
        score(args.work_dir)


if __name__ == "__main__":
    main()
