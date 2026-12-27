"""Score Make-It-Animatable on ten frozen Articulation XL2 test meshes."""

import argparse
import hashlib
import json
from pathlib import Path

SEED = 923


def read_split(fixture):
    import numpy as np
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(**fixture["download"]))
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    # The original split is a NumPy object array, so verify it before unpickling.
    if digest.hexdigest() != fixture["sha256"]:
        raise ValueError(f"Unexpected Articulation XL2 test file: {path}")
    with np.load(path, allow_pickle=True) as split:
        return split["arr_0"]


def score_joints(pairs, joints, bones):
    import numpy as np
    from eval_utils import (
        bone2bone_chamfer_dist,
        chamfer_dist,
        oneway_chamfer,
        sample_skel,
    )

    heads, tails = pairs[:, :3], pairs[:, 3:]
    endpoints = np.concatenate([heads, tails])
    indexes = np.arange(len(heads))
    predicted_bones = np.stack([indexes, indexes + len(heads)], axis=1)
    return {
        "J2J_chamfer": float(chamfer_dist(heads, joints)),
        "J2B_chamfer": float(
            (
                oneway_chamfer(heads, sample_skel(joints, bones))
                + oneway_chamfer(joints, sample_skel(endpoints, predicted_bones))
            )
            / 2
        ),
        "B2B_chamfer": float(
            bone2bone_chamfer_dist(endpoints, predicted_bones, joints, bones)
        ),
    }


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    import numpy as np

    from tianyi.models.make_it_animatable.infer import load_model, predict

    fixture = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    split = read_split(fixture)
    model = load_model(SEED, device)
    rows, predictions = [], {}
    for index, sample in enumerate(fixture["samples"]):
        item = split[sample["index"]]
        if str(item["uuid"]) != sample["uuid"]:
            raise ValueError(f"Unexpected UUID at test index {sample['index']}.")
        vertices = np.asarray(item["vertices"], dtype=np.float32)
        faces = np.asarray(item["faces"], dtype=np.int64)
        pairs, center, scale = predict(model, vertices, faces, SEED + index)
        joints = (np.asarray(item["joints"], dtype=np.float32) - center) / scale
        bones = np.asarray(item["bones"], dtype=np.int64)
        metrics = score_joints(pairs, joints, bones)
        rows.append({**sample, "metrics": metrics})
        predictions[f"pred_joints_{index:02d}"] = pairs[:, :3]
        predictions[f"pred_tails_{index:02d}"] = pairs[:, 3:]
        predictions[f"gt_joints_{index:02d}"] = joints

    means = {
        metric: float(np.mean([row["metrics"][metric] for row in rows]))
        for metric in rows[0]["metrics"]
    }
    result = {"sample_count": len(rows), "mean_scores": means, "samples": rows}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "predictions.npz", **predictions)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (args.output_dir / "metrics.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
