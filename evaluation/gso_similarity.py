"""Score registered GSO meshes with trimmed similarity ICP and squared Chamfer."""

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def surface_points(path):
    mesh = trimesh.load(path, force="mesh", process=False, skip_materials=True)
    return trimesh.sample.sample_surface(mesh, 10000, seed=417)[0]


def fit_similarity(source, target):
    center_source = source.mean(0)
    center_target = target.mean(0)
    source_centered = source - center_source
    target_centered = target - center_target
    _, source_axes = np.linalg.eigh(source_centered.T @ source_centered)
    _, target_axes = np.linalg.eigh(target_centered.T @ target_centered)
    source_axes = source_axes[:, ::-1]
    target_axes = target_axes[:, ::-1]
    tree = cKDTree(target)
    best = None
    for signs in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]):
        rotation = target_axes @ np.diag(signs) @ source_axes.T
        if np.linalg.det(rotation) < 0:
            rotation[:, 2] *= -1
        scale = np.sqrt(np.mean(target_centered**2) / np.mean(source_centered**2))
        translation = center_target - scale * rotation @ center_source
        for _ in range(30):
            aligned = scale * (source @ rotation.T) + translation
            distances, indices = tree.query(aligned)
            keep = distances <= np.quantile(distances, 0.8)
            selected_source = source[keep]
            selected_target = target[indices[keep]]
            center_u = selected_source.mean(0)
            center_v = selected_target.mean(0)
            u = selected_source - center_u
            v = selected_target - center_v
            left, singular, right = np.linalg.svd(u.T @ v)
            sign = np.eye(3)
            sign[-1, -1] = np.linalg.det(right.T @ left.T)
            rotation = right.T @ sign @ left.T
            scale = float(np.sum(singular * np.diag(sign)) / np.sum(u * u))
            translation = center_v - scale * rotation @ center_u
        aligned = scale * (source @ rotation.T) + translation
        distance = float(
            np.mean(tree.query(aligned)[0] ** 2)
            + np.mean(cKDTree(aligned).query(target)[0] ** 2)
        )
        if best is None or distance < best[0]:
            best = distance, scale, rotation, translation
    return best


def score_mesh(prediction, reference, transform):
    target = surface_points(reference) @ transform[:3, :3].T + transform[:3, 3]
    distance, scale, rotation, translation = fit_similarity(
        surface_points(prediction), target
    )
    return {
        "squared_chamfer": distance,
        "icp_scale": float(scale),
        "icp_rotation": rotation.tolist(),
        "icp_translation": translation.tolist(),
    }
