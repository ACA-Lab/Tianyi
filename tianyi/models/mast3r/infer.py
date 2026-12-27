"""Estimate relative camera pose from two images with MASt3R."""

import argparse
import json
import random
from pathlib import Path

MODEL = {
    "repo_id": "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric",
    "revision": "06e7259f34c3060f322df5cb0c7b9094f57e41fc",
}


def solve_pose(first, second, *, focal, sizes):
    import cv2
    import numpy as np

    if len(first) < 8:
        return {"status": "failed", "reason": "fewer_than_8_matches"}

    first, second = [
        (np.asarray(points, dtype=np.float64) - np.asarray(size) / 2) / length
        for points, size, length in zip((first, second), sizes, focal)
    ]
    threshold = sum(1.0 / length for length in focal) / 2
    cv2.setRNGSeed(42)
    try:
        essential, mask = cv2.findEssentialMat(
            first,
            second,
            np.eye(3),
            method=cv2.RANSAC,
            prob=0.999,
            threshold=threshold,
            maxIters=10000,
        )
    except cv2.error:
        essential = None
    if essential is None or mask is None:
        return {"status": "failed", "reason": "essential_estimation_failed"}

    best = None
    for matrix in essential.reshape(-1, 3, 3):
        try:
            count, rotation, translation, _ = cv2.recoverPose(
                matrix, first, second, np.eye(3), mask=mask.copy()
            )
        except cv2.error:
            continue
        if count >= 8 and (best is None or count > best[0]):
            best = count, rotation, translation
    if best is None:
        return {"status": "failed", "reason": "pose_recovery_failed"}

    count, rotation, translation = best
    return {
        "status": "valid",
        "rotation_camera_1_from_0": rotation.tolist(),
        "translation_direction_camera_1_from_0": translation[:, 0].tolist(),
        "estimated_focals": focal,
        "inliers": count,
    }


def predict_pair(model, images, *, device="cuda"):
    import mast3r.utils.path_to_dust3r  # noqa: F401
    import numpy as np
    import torch
    from dust3r.inference import inference
    from dust3r.post_process import estimate_focal_knowing_depth
    from dust3r.utils.image import load_images
    from mast3r.fast_nn import fast_reciprocal_NNs

    first, second = load_images(images, size=512, verbose=False)
    with torch.inference_mode():
        forward = inference([(first, second)], model, device, verbose=False)
        reverse = inference([(second, first)], model, device, verbose=False)
        points0, points1 = fast_reciprocal_NNs(
            forward["pred1"]["desc"][0],
            forward["pred2"]["desc"][0],
            subsample_or_initxy1=8,
            device=device,
            dist="dot",
            block_size=2**13,
        )
        sizes = [
            tuple(reversed([int(v) for v in result["view1"]["true_shape"].reshape(-1)]))
            for result in (forward, reverse)
        ]
        valid = np.ones(len(points0), dtype=bool)
        for points, size in zip((points0, points1), sizes):
            valid &= ((points >= 3) & (points < np.asarray(size) - 3)).all(axis=1)
        focals = [
            float(
                estimate_focal_knowing_depth(
                    points,
                    points.new_tensor((width / 2, height / 2)),
                    focal_mode="weiszfeld",
                )
            )
            for points, (width, height) in zip(
                (forward["pred1"]["pts3d"], reverse["pred1"]["pts3d"]), sizes
            )
        ]
    if not all(np.isfinite(focals)) or min(focals) <= 0:
        return {"status": "failed", "reason": "invalid_estimated_focal"}
    return solve_pose(points0[valid], points1[valid], focal=focals, sizes=sizes)


def generate(requests, output, *, device="cuda"):
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from mast3r.model import AsymmetricMASt3R

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    checkpoint = snapshot_download(
        **MODEL, allow_patterns=["config.json", "model.safetensors"]
    )
    model = AsymmetricMASt3R.from_pretrained(checkpoint).to(device).eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as results:
        for request in requests:
            pose = predict_pair(model, request["images"], device=device)
            results.write(json.dumps({"id": request["id"], "pose": pose}) + "\n")


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--images", nargs=2)
    mode.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    requests = (
        [json.loads(line) for line in args.requests.read_text().splitlines()]
        if args.requests
        else [{"id": "pair", "images": args.images}]
    )
    generate(requests, args.output, device=device)


if __name__ == "__main__":
    main()
