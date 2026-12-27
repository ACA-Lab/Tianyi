"""Evaluate MIDI-3D on the registered GSO fire engine RGB-D fixture."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

from tianyi.models.midi_3d.infer import CONFIG, reconstruct

FIXTURE = Path(__file__).with_name("fixture.json")


def prepare(directory, archive, fixture):
    from evaluation.gso_geometry._dataset import unproject
    from evaluation.gso_registered_data import save_checked

    key = fixture["object_key"]
    views = fixture["view_indices"]
    image = directory / "input.png"
    source = archive.read(f"{key}/rgb/{views[0]:06d}.png")
    save_checked(image, source, fixture["input_sha256"])
    mask = directory / "mask.png"
    with Image.open(image) as rgb:
        foreground = np.any(
            np.array(rgb.convert("RGB")) < fixture["foreground_threshold"], axis=-1
        )
    Image.fromarray(foreground.astype(np.uint8) * 255).save(mask)

    seed = fixture["pointcloud_seed"]
    rng = np.random.default_rng(seed)
    points = np.concatenate([unproject(archive, key, index, rng) for index in views])
    chosen = np.random.default_rng(seed).choice(
        len(points), fixture["pointcloud_points"], replace=False
    )
    reference = directory / "reference.npy"
    np.save(reference, np.ascontiguousarray(points[chosen]), allow_pickle=False)
    if (
        hashlib.sha256(reference.read_bytes()).hexdigest()
        != fixture["pointcloud_sha256"]
    ):
        raise ValueError(
            "The reconstructed fire engine cloud differs from the frozen fixture"
        )
    return image, mask, reference


def normalize(points):
    points = np.asarray(points, dtype=np.float64)
    indices = np.linspace(0, len(points) - 1, min(10_000, len(points)), dtype=int)
    points = points[indices]
    points -= points.mean(axis=0)
    rms = np.sqrt(np.mean(np.sum(points * points, axis=1)))
    return points / rms, float(rms)


def score(mesh, reference):
    scene = trimesh.load(mesh, force="scene")
    predicted, pred_rms = normalize(scene.to_geometry().vertices)
    target, target_rms = normalize(np.load(reference, allow_pickle=False))
    source_axes = np.linalg.svd(predicted - predicted.mean(0), full_matrices=False)[2].T
    target_axes = np.linalg.svd(target - target.mean(0), full_matrices=False)[2].T
    target_tree = cKDTree(target)
    scores = []
    for signs in product((-1, 1), repeat=3):
        rotation = source_axes @ np.diag(signs) @ target_axes.T
        if np.linalg.det(rotation) < 0:
            continue
        aligned = predicted @ rotation
        forward = target_tree.query(aligned)[0]
        backward = cKDTree(aligned).query(target)[0]
        p2g = float(np.sqrt(np.mean(forward * forward)))
        g2p = float(np.sqrt(np.mean(backward * backward)))
        scores.append((p2g + g2p, p2g, g2p))
    distance, forward, backward = min(scores)
    return {
        "chamfer_l2_normalized": distance,
        "pred_to_gt_rmse_normalized": forward,
        "gt_to_pred_rmse_normalized": backward,
        "isotropic_scale_gt_over_pred": target_rms / pred_rms,
    }


def main(generate=reconstruct):
    from evaluation.gso_registered_data import rendering_archive

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/midi_3d/gso1")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    fixture = json.loads(FIXTURE.read_text())
    with ZipFile(rendering_archive()) as archive:
        image, mask, reference = prepare(output, archive, fixture)
    mesh = output / "scene.glb"
    if not args.score_only:
        config = json.loads(CONFIG.read_text())
        generate(config, image, mask, mesh, fixture["seed"])
    metrics = {
        "object_key": fixture["object_key"],
        "seed": fixture["seed"],
        **score(mesh, reference),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
