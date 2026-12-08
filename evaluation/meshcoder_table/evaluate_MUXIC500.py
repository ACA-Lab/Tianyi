"""Prepare MeshCoder's office-table fixture and score the MetaX C500 mesh."""

import numpy as np
import torch
import trimesh

from evaluation.meshcoder_table.evaluate import (
    POINT_SAMPLES,
    POINT_SEED,
    load_table,
    main,
)


def prepare(directory):
    vertices, faces = load_table(directory)
    triangles = torch.from_numpy(vertices)[torch.from_numpy(faces)]
    sides = triangles[:, 1:] - triangles[:, :1]
    areas = sides[:, 0].cross(sides[:, 1], dim=1).norm(dim=1) / 2
    generator = torch.Generator().manual_seed(POINT_SEED)
    sampled = torch.multinomial(
        areas, POINT_SAMPLES, replacement=True, generator=generator
    )
    selected = triangles[sampled]
    u, v = torch.rand(2, POINT_SAMPLES, generator=generator)
    radius = u.sqrt()
    points = (
        (1 - radius)[:, None] * selected[:, 0]
        + (radius * (1 - v))[:, None] * selected[:, 1]
        + (radius * v)[:, None] * selected[:, 2]
    )
    np.savez(directory / "points.npz", points=points.numpy()[None])
    trimesh.Trimesh(vertices, faces, process=False).export(directory / "reference.ply")


if __name__ == "__main__":
    main(prepare)
