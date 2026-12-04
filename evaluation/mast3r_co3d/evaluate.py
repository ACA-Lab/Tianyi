"""Evaluate MASt3R relative poses on the archived CO3D 10-scene subset."""

import argparse
import json
import math
import os
import subprocess
from hashlib import sha256
from pathlib import Path
from statistics import fmean

PAIRS = ((0, 1), (1, 4), (3, 4), (6, 7))
FIXTURE = Path(__file__).with_name("images.json")


def prepare(output):
    from evaluation.co3d_pose.data import opencv_extrinsic, scenes

    hashes = json.loads(FIXTURE.read_text())
    with (
        (output / "requests.jsonl").open("w") as requests,
        (output / "targets.jsonl").open("w") as targets,
    ):
        for scene, images, annotations in scenes(output, limit=len(hashes)):
            for index, digest in hashes[scene].items():
                if sha256(images[int(index)].read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Unexpected CO3D frame {scene}/{index}")
            cameras = [opencv_extrinsic(ann) for ann in annotations]
            for first, second in PAIRS:
                request_id = f"{scene}/{first}-{second}"
                rotation = cameras[second][:, :3] @ cameras[first][:, :3].T
                translation = cameras[second][:, 3] - rotation @ cameras[first][:, 3]
                requests.write(
                    json.dumps(
                        {
                            "id": request_id,
                            "images": [str(images[first]), str(images[second])],
                        }
                    )
                    + "\n"
                )
                targets.write(
                    json.dumps(
                        {
                            "id": request_id,
                            "scene": scene,
                            "rotation": rotation.tolist(),
                            "translation": translation.tolist(),
                        }
                    )
                    + "\n"
                )


def pose_error(pose, truth):
    import numpy as np

    if pose["status"] == "failed":
        return math.inf, math.inf

    def rotation(matrix):
        u, _, v = np.linalg.svd(np.asarray(matrix, dtype=np.float64))
        return u @ v

    def direction(vector):
        vector = np.asarray(vector, dtype=np.float64)
        return vector / np.linalg.norm(vector)

    predicted = rotation(pose["rotation_camera_1_from_0"])
    target = rotation(truth["rotation"])
    cosine_r = (np.trace(predicted @ target.T) - 1) / 2
    cosine_t = direction(pose["translation_direction_camera_1_from_0"]) @ direction(
        truth["translation"]
    )
    return tuple(
        math.degrees(math.acos(np.clip(v, -1.0, 1.0))) for v in (cosine_r, cosine_t)
    )


def score(output):
    import numpy as np

    predictions = [
        json.loads(line) for line in (output / "poses.jsonl").read_text().splitlines()
    ]
    targets = [
        json.loads(line) for line in (output / "targets.jsonl").read_text().splitlines()
    ]
    if [p["id"] for p in predictions] != [t["id"] for t in targets] or len(
        targets
    ) != 40:
        raise ValueError("Expected 40 predicted poses in fixture order")

    scenes = {}
    for prediction, target in zip(predictions, targets):
        rotation, translation = pose_error(prediction["pose"], target)
        entry = {"id": target["id"], "status": prediction["pose"]["status"]}
        if math.isfinite(rotation) and math.isfinite(translation):
            entry.update(rotation_error_deg=rotation, translation_error_deg=translation)
        scenes.setdefault(target["scene"], []).append(entry)

    summary = {}
    for scene, pairs in scenes.items():
        errors = [
            max(
                pair.get("rotation_error_deg", math.inf),
                pair.get("translation_error_deg", math.inf),
            )
            for pair in pairs
        ]
        counts, _ = np.histogram(errors, bins=np.arange(31))
        summary[scene] = {
            "auc30": float(np.cumsum(counts / len(pairs)).mean()),
            "pairs": pairs,
        }

    metrics = {
        "auc30": fmean(row["auc30"] for row in summary.values()),
        "failed_pairs": sum(p["pose"]["status"] == "failed" for p in predictions),
        "scenes": summary,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics["auc30"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "prepare", "score"), default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/mast3r_co3d"))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.output_dir)
        return
    if args.stage == "score":
        score(args.output_dir)
        return

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    root = Path(__file__).resolve().parents[2]
    cpu = [
        "bash",
        str(root / "scripts/run_a100.sh"),
        "a100-cu124-parquet19-cpu",
        "python",
        "-m",
        "evaluation.mast3r_co3d.evaluate",
        "--output-dir",
        "/outputs",
        "--stage",
    ]
    subprocess.run([*cpu, "prepare"], env=env, check=True)
    subprocess.run(
        [
            "bash",
            str(root / "tianyi/models/mast3r/run.sh"),
            "--requests",
            "/outputs/requests.jsonl",
            "--output",
            "/outputs/poses.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*cpu, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
