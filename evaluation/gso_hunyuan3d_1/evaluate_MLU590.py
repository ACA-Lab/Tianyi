"""Evaluate Hunyuan3D-1 on ten registered Google Scanned Objects."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def evaluate(output):
    import numpy as np

    from evaluation.gso_registered_data import prepare_registered_rgb
    from evaluation.gso_tableware.score import chamfer
    from tianyi.platforms.MLU_590.hunyuan3d_1.infer import load_model, reconstruct

    fixtures = list(prepare_registered_rgb(output, count=10))
    model = load_model()
    scores = []
    for position, row, directory in fixtures:
        seed = 42 + position
        mesh = reconstruct(model, directory / "input.png", directory, seed)
        result = chamfer(
            mesh, directory / "reference.obj", np.asarray(row["gt_transform"])
        )
        scores.append({"object_key": row["object_key"], "seed": seed, **result})
    metrics = {
        "metric": "GSO10 registered surface Chamfer-L1",
        "value": float(np.mean([row["chamfer"] for row in scores])),
        "score_count": len(scores),
        "objects": scores,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Chamfer-L1: {metrics['value']:.8f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["hunyuan3d_1"], required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        evaluate(Path("/outputs"))
        return
    output = (
        args.output_dir or ROOT / "outputs/MLU_590" / args.model / "gso_hunyuan3d_1"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--hunyuan3d1",
            "-m",
            "evaluation.gso_hunyuan3d_1.evaluate_MLU590",
            "--model",
            args.model,
            "--worker",
        ],
        check=True,
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
    )


if __name__ == "__main__":
    main()
