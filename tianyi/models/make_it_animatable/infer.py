"""Predict the Make-It-Animatable joint heads and tails for a triangle mesh."""

import argparse
from pathlib import Path

MODEL = "jasongzy/Make-It-Animatable"
REVISION = "ca0daf6cb164f939e77bf32667513fc7558d5f98"
CHECKPOINT = "output/best/new/joints.pth"
SURFACE_POINTS = 32768


def load_model(seed, device="cuda"):
    import torch
    from huggingface_hub import hf_hub_download
    from model import PCAE
    from util.dataset_mixamo import JOINTS_NUM, KINEMATIC_TREE

    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    model = PCAE(
        N=SURFACE_POINTS,
        input_normal=False,
        deterministic=True,
        hierarchical_ratio=0.5,
        output_dim=JOINTS_NUM,
        kinematic_tree=KINEMATIC_TREE,
        predict_bw=False,
        predict_joints=True,
        predict_joints_tail=True,
        joints_attn_causal=True,
    )
    model.load(hf_hub_download(MODEL, CHECKPOINT, revision=REVISION))
    return model.to(device).eval()


def predict(model, vertices, faces, seed):
    import numpy as np
    import torch
    import trimesh

    center = vertices.mean(axis=0)
    scale = float(np.linalg.norm(vertices - center, axis=1).max())
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError("The mesh must have a finite, nonzero radius.")

    np.random.seed(seed)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    points, _ = trimesh.sample.sample_surface(mesh, SURFACE_POINTS)
    points = np.asarray((points - center) / scale, dtype=np.float32)
    with torch.inference_mode():
        device = next(model.parameters()).device
        joints = model(torch.from_numpy(points).unsqueeze(0).to(device)).joints
    pairs = joints[0].float().cpu().numpy()
    if pairs.shape != (52, 6) or not np.isfinite(pairs).all():
        raise ValueError("Expected 52 finite joint head and tail pairs.")
    return pairs, center, scale


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mesh", required=True, type=Path, help="NPZ with vertices and faces"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=923)
    args = parser.parse_args()

    import numpy as np

    with np.load(args.mesh) as mesh:
        vertices = np.asarray(mesh["vertices"], dtype=np.float32)
        faces = np.asarray(mesh["faces"], dtype=np.int64)
    pairs, center, scale = predict(
        load_model(args.seed, device), vertices, faces, args.seed
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, heads=pairs[:, :3], tails=pairs[:, 3:], center=center, scale=scale
    )


if __name__ == "__main__":
    main()
