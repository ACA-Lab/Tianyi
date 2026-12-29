"""Score an Omni reconstruction conditioned on the reference mesh extents."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import trimesh

from evaluation.hy3d_test_object.data import prepare
from evaluation.hy3d_test_object.score import score_mesh


def main(*, device=None, model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["hunyuan3d_omni"])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--platform", choices=("A100", "MUXI_C500"), default="A100")
    args = parser.parse_args()
    namespace = (
        "tianyi.platforms.MUXI_C500" if args.platform == "MUXI_C500" else model_package
    )
    inference = import_module(f"{namespace}.{args.model}.infer")
    images, reference = prepare({"front": "000.png"}, args.output_dir / "inputs")
    mesh = trimesh.load(reference, force="mesh", process=False)
    bbox = mesh.extents / mesh.extents.max()
    output = args.output_dir / "generated.glb"
    inference.reconstruct(
        images["front"], bbox, output, **({"device": device} if device else {})
    )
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
