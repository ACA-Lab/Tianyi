"""Reconstruct five Google Scanned Objects and score their surface voxels."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]


def prepare(output):
    fixtures = json.loads((ROOT / "evaluation/gso_sf3d/fixtures.json").read_text())[:5]
    meshes = output / "meshes"
    meshes.mkdir(exist_ok=True)
    rows = []
    for index, fixture in enumerate(fixtures):
        path = meshes / f"{index:02}.obj"
        with urlopen(fixture["mesh_url"], timeout=90) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != fixture["mesh_sha256"]:
            raise ValueError(f"Unexpected GSO mesh for {fixture['object_key']}")
        path.write_bytes(content)
        rows.append(
            {
                "object_key": fixture["object_key"],
                "mesh": f"/outputs/meshes/{path.name}",
                "output": f"/outputs/reconstructions/{index:02}.npz",
            }
        )
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gso_voxel"))
    directory = parser.parse_args().output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    prepare(directory)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(directory)}
    subprocess.run(
        [
            ROOT / "tianyi/models/shape_3d_vqvae/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-py310-cpu",
            "python",
            "-m",
            "evaluation.gso_voxel.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
