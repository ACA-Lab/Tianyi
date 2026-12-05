"""Score relative GSO camera pose from the saved coordinate maps."""

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

FIXTURES = Path(__file__).with_name("fixtures.json")
SIZE = 256


def camera_intrinsics(path, foreground):
    y, x = np.nonzero(foreground)
    side_float = max(y.max() - y.min(), x.max() - x.min()) * 1.2
    left = int((x.min() + x.max()) / 2 - side_float / 2)
    top = int((y.min() + y.max()) / 2 - side_float / 2)
    scale = SIZE / int(side_float)
    matrix = np.loadtxt(path).reshape(4, 4)[:3, :3].copy()
    matrix[0, 0] *= scale
    matrix[1, 1] *= scale
    matrix[0, 2] = (matrix[0, 2] - left + 0.5) * scale - 0.5
    matrix[1, 2] = (matrix[1, 2] - top + 0.5) * scale - 0.5
    return matrix


def estimate_pose(pointmap, mask, intrinsics, seed):
    y, x = np.nonzero(mask > 0.5)
    points = np.asarray(pointmap[:, y, x].T, dtype=np.float64)
    points[:, 2] *= -1  # The native LucidFusion graph flips the coordinate-map z axis.
    pixels = np.column_stack((x, y)).astype(np.float64)
    finite = np.isfinite(points).all(axis=1)
    points, pixels = points[finite], pixels[finite]
    if len(points) > 8192:
        selected = np.random.default_rng(seed).choice(len(points), 8192, replace=False)
        points, pixels = points[selected], pixels[selected]
    if len(points) < 8:
        return None
    cv2.setRNGSeed(seed)
    ok, rotation, translation, inliers = cv2.solvePnPRansac(
        points,
        pixels,
        intrinsics,
        None,
        iterationsCount=1000,
        reprojectionError=4.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 8:
        return None
    world_to_camera = np.eye(4)
    world_to_camera[:3, :3] = cv2.Rodrigues(rotation)[0]
    world_to_camera[:3, 3] = translation[:, 0]
    return np.linalg.inv(world_to_camera)


def pair_errors(poses, references, i, j):
    if poses[i] is None or poses[j] is None:
        return 180.0, 180.0
    estimated = np.linalg.inv(poses[i]) @ poses[j]
    expected = np.linalg.inv(references[i]) @ references[j]
    a, b = estimated[:3, 3], expected[:3, 3]
    a_norm, b_norm = np.linalg.norm(a), np.linalg.norm(b)
    if a_norm <= 1e-8 or b_norm <= 1e-8:
        return 180.0, 180.0
    rotation = cv2.Rodrigues(estimated[:3, :3].T @ expected[:3, :3])[0]
    cosine = float(np.clip(a @ b / (a_norm * b_norm), -1, 1))
    return float(np.linalg.norm(rotation) * 180 / np.pi), float(
        np.degrees(np.arccos(cosine))
    )


def score(output):
    results = []
    errors = []
    for row in json.loads(FIXTURES.read_text()):
        name = row["id"]
        folder = output / "dataset" / name
        with np.load(output / "pointmaps" / f"{name}.npz") as prediction:
            maps, masks = prediction["pointmaps"], prediction["masks"]
        if maps.shape != (4, 3, SIZE, SIZE) or masks.shape != (4, SIZE, SIZE):
            raise ValueError(f"Unexpected pointmap or mask shape for {name}")
        poses, references = [], []
        for slot, (pointmap, mask) in enumerate(zip(maps, masks)):
            with Image.open(folder / f"masks/{slot:02}.png") as image:
                foreground = np.asarray(image) > 127
            intrinsics = camera_intrinsics(
                folder / f"intrinsics_{slot:02}.txt", foreground
            )
            poses.append(estimate_pose(pointmap, mask, intrinsics, row["seed"] + slot))
            references.append(np.loadtxt(folder / f"pose_{slot:02}.txt").reshape(4, 4))
        pairs = []
        for i, j in itertools.combinations(range(4), 2):
            rotation, translation = pair_errors(poses, references, i, j)
            errors.append(max(rotation, translation))
            pairs.append(
                {
                    "i": i,
                    "j": j,
                    "rotation_deg": rotation,
                    "translation_deg": translation,
                }
            )
        results.append(
            {
                "object": row["object"],
                "pnp_success": sum(p is not None for p in poses),
                "pairs": pairs,
            }
        )
    ordered = [0, *sorted(errors)]
    recall = list(np.linspace(0, 1, len(ordered)))
    stop = int(np.searchsorted(ordered, 20))
    return {
        "auc20": float(
            np.trapz(recall[:stop] + [recall[stop - 1]], ordered[:stop] + [20]) / 20
        ),
        "pair_count": len(errors),
        "objects": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    output = parser.parse_args().output_dir
    result = score(output)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["auc20"])


if __name__ == "__main__":
    main()
