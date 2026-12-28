"""Score the five unobserved panorama faces against Holo360D mesh depth."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import requests
import torch
from external import equilib
from scipy.ndimage import distance_transform_edt
from utils.depth import z_distance_to_depth

from evaluation.zip_members import download_member
from tianyi.models.dreamcube.infer import generate, load_model

FACES = ("F", "R", "B", "L", "U", "D")
PROMPTS = [
    f"Continue the same indoor scene {direction}."
    for direction in (
        "toward the front",
        "toward the right",
        "toward the back",
        "toward the left",
        "above",
        "below",
    )
]


def cubemap(image, size, *, clip):
    return equilib.equi2cube(
        image,
        rots={"yaw": 0.0, "pitch": 0.0, "roll": 0.0},
        w_face=size,
        cube_format="dict",
        clip_output=clip,
    )


def prepare(rgb_path, depth_path, device):
    rgb = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (1024, 512), interpolation=cv2.INTER_AREA)
    depth = cv2.resize(
        cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED),
        (1024, 512),
        interpolation=cv2.INTER_NEAREST,
    )
    valid = np.isfinite(depth) & (depth > 0)
    if valid.all():
        filled = depth
    else:
        indices = distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        filled = depth[tuple(indices)]
    front = (
        cubemap(torch.from_numpy(rgb).permute(2, 0, 1).to(device), 512, clip=True)["F"]
        .permute(1, 2, 0)
        .cpu()
        .numpy()
        .astype(np.uint8)
    )
    front_depth = (
        cubemap(torch.from_numpy(filled)[None].to(device), 512, clip=False)["F"][0]
        .cpu()
        .numpy()
    )
    target = cubemap(torch.from_numpy(depth)[None].to(device), 256, clip=False)
    return (
        front,
        front_depth,
        np.stack([target[face][0].cpu().numpy() for face in FACES]),
    )


def radial_depth(z_faces):
    radial = z_distance_to_depth(
        z_faces.reshape(6, 512, 512, 1), fov_x=90.0, fov_y=90.0
    )
    return np.stack(
        [
            cv2.resize(
                face.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA
            )
            for face in radial
        ]
    )


def score(predicted, ground_truth):
    target = ground_truth.astype(np.float64)
    target[[1, 2]] = target[[1, 2], :, ::-1]
    target[4] = target[4, ::-1, :]
    rows = []
    for i in range(1, 6):
        valid = np.isfinite(target[i]) & (target[i] > 0.1) & (target[i] < 80)
        truth = target[i, valid]
        pixels = predicted[i, valid].astype(np.float64)
        if not np.isfinite(pixels).all():
            raise ValueError(f"Nonfinite predicted depth on face {FACES[i]}")
        error = pixels - truth
        rows.append(
            {
                "face": FACES[i],
                "pixels": len(truth),
                "absrel": float(np.mean(np.abs(error) / truth)),
                "rmse_m": float(np.sqrt(np.mean(error**2))),
                "negative_fraction": float(np.mean(pixels < 0)),
            }
        )
    counts = [row["pixels"] for row in rows]
    return {
        "absrel": float(np.average([row["absrel"] for row in rows], weights=counts)),
        "rmse_m": float(
            np.sqrt(np.average([row["rmse_m"] ** 2 for row in rows], weights=counts))
        ),
        "faces": rows,
    }


def main(load=load_model, predict=generate, *, projection_device=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["dreamcube"])
    parser.add_argument("--output-dir", required=True, type=Path)
    output = parser.parse_args().output_dir
    fixture = json.loads(Path(__file__).with_name("frames.json").read_text())
    model = load()
    results = []
    with requests.Session() as session:
        for sample in fixture["samples"]:
            paths = [
                download_member(
                    session,
                    fixture["url"] + f"?r={spec['offset']}",
                    spec["name"],
                    spec,
                    output / "data",
                )
                for spec in (sample["rgb"], sample["depth"])
            ]
            front, depth, target = prepare(
                *paths, device=projection_device or model.device
            )
            rgb, z_faces = predict(model, front, depth, PROMPTS)
            predicted = radial_depth(z_faces)
            np.savez_compressed(
                output / f"{sample['stem']}.npz",
                rgb=rgb,
                z_depth=z_faces,
                radial_depth=predicted,
                target=target,
            )
            results.append({"timestamp": sample["stem"], **score(predicted, target)})
    metrics = {
        "samples": results,
        "absrel": float(np.mean([row["absrel"] for row in results])),
        "rmse_m": float(np.mean([row["rmse_m"] for row in results])),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
