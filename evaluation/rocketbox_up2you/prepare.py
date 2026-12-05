"""Render the fixed Rocketbox meshes using the archived orthographic cameras."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import trimesh
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw

from evaluation.rocketbox_up2you.protocol import SAMPLES

DATASET = "codepawl/rocketbox-avatars-glb"
REVISION = "0df5f539f8a243eca03e3eff5ef0e0297059e381"
ANGLES = range(0, 360, 40)
SIZE = 512
HEIGHT_M = 1.70
FRAME_W = 2.05
FRAME_H = 1.95


def load_meshes(path):
    scene = trimesh.load(path, force="scene", process=False)
    meshes = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name].copy()
        mesh.apply_transform(transform)
        if len(mesh.faces):
            meshes.append(mesh)
    return meshes


def render(meshes, angle, center, scale):
    theta = math.radians(angle)
    forward = np.array([math.sin(theta), 0.0, math.cos(theta)])
    right = np.array([math.cos(theta), 0.0, -math.sin(theta)])
    up = np.array([0.0, 1.0, 0.0])
    light = 0.18 * forward + 0.45 * right + 0.75 * up
    light /= np.linalg.norm(light)

    triangles, depths, colors = [], [], []
    for mesh in meshes:
        vertices = (mesh.vertices - center) * scale
        faces = vertices[mesh.faces]
        x, y = faces @ right, faces @ up
        triangles.append(np.stack([x, y], axis=-1))
        depths.append(faces @ forward)
        shade = 0.42 + 0.58 * np.abs(mesh.face_normals.astype(np.float64) @ light)
        colors.append(
            np.clip(np.array([154, 164, 174])[None, :] * shade[:, None], 0, 255).astype(
                np.uint8
            )
        )
    xy = np.concatenate(triangles)
    z = np.concatenate(depths)
    color = np.concatenate(colors)
    pixels = np.empty_like(xy)
    pixels[..., 0] = SIZE / 2 + (xy[..., 0] / FRAME_W) * SIZE
    pixels[..., 1] = SIZE / 2 - (xy[..., 1] / FRAME_H) * SIZE

    image = Image.new("RGB", (SIZE, SIZE), (250, 250, 250))
    draw = ImageDraw.Draw(image)
    for i in np.argsort(z.mean(axis=1)):
        points = [(int(round(x)), int(round(y))) for x, y in pixels[i]]
        draw.polygon(points, fill=tuple(int(value) for value in color[i]))
    return image


def prepare_sample(root, identity, digest, *, mesh_only=False):
    source = Path(
        hf_hub_download(
            DATASET,
            f"engine/{identity}/{identity}.glb",
            repo_type="dataset",
            revision=REVISION,
            local_dir=root / "dataset",
        )
    )
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected Rocketbox mesh: {identity}")
    if mesh_only:
        return

    meshes = load_meshes(source)
    vertices = np.concatenate([mesh.vertices for mesh in meshes])
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    center = (low + high) / 2
    scale = HEIGHT_M / (high[1] - low[1])
    folder = root / "views" / identity
    folder.mkdir(parents=True, exist_ok=True)
    for index, angle in enumerate(ANGLES):
        render(meshes, angle, center, scale).save(
            folder / f"{index:02d}_{angle:03d}deg.png"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-only", action="store_true")
    args = parser.parse_args()
    root = Path("/outputs")
    for identity, digest in SAMPLES:
        prepare_sample(root, identity, digest, mesh_only=args.mesh_only)


if __name__ == "__main__":
    main()
