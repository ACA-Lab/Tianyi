"""Run the shared PhysX GSO geometry benchmark on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]


def evaluate():
    from evaluation.gso_geometry._dataset import prepare
    from evaluation.gso_registered_data import rendering_archive
    from evaluation.physx_gso.evaluate import FIXTURES, POSITION, score
    from tianyi.platforms.MUXI_C500.physx_omni.infer import generate

    output = Path("/outputs")
    (output / "inputs").mkdir(exist_ok=True)
    (output / "references").mkdir(exist_ok=True)
    fixture = json.loads(FIXTURES.read_text())[POSITION]
    with ZipFile(rendering_archive()) as archive:
        prepare(archive, fixture, POSITION, output)
    name = fixture["object_id"]
    mesh = generate(output / "inputs" / f"{name}.png", output / "mesh.ply")
    result = {
        "model": "physx_omni",
        "metric": "GSO 24-orientation ICP symmetric Chamfer-L1",
        "object": fixture["key"],
        **score(mesh, output / "references" / f"{name}.npy"),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("physx_omni",), default="physx_omni")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/physx_omni_gso_muxic500")
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/physx-omni:/opt/tianyi/transformers-4.51:"
            "/opt/tianyi/trellis-muxic500:/opt/tianyi/trellis-muxic500/deps"
        ),
    }
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-c",
            "from evaluation.physx_gso.evaluate_MUXIC500 import evaluate; evaluate()",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
