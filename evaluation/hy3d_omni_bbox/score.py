"""Score an Omni reconstruction conditioned on the reference mesh extents."""

import argparse
import json
from pathlib import Path

import trimesh

from evaluation.hy3d_test_object.data import prepare
from evaluation.hy3d_test_object.score import score_mesh
from tianyi.models.hunyuan3d_omni.infer import reconstruct


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["hunyuan3d_omni"])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    images, reference = prepare({"front": "000.png"}, args.output_dir / "inputs")
    mesh = trimesh.load(reference, force="mesh", process=False)
    bbox = mesh.extents / mesh.extents.max()
    output = args.output_dir / "generated.glb"
    reconstruct(images["front"], bbox, output, device=device)
    metrics = {
        "metric": "GT-bbox-conditioned bbox-normalized ICP Chamfer-L1",
        "samples": 1,
        "reference_bbox": bbox.tolist(),
        **score_mesh(output, reference),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
