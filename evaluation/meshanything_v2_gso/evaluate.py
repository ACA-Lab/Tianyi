"""Download the frozen GSO mesh, simplify it and measure surface distance."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_URL = (
    "https://fuel.gazebosim.org/1.0/GoogleResearch/models/"
    "U_By_Kotex_Sleek_Regular_Unscented_Tampons_36_Ct_Box/1/files/meshes/model.obj"
)
REFERENCE_SHA256 = "54d4f8ded31b01aaf9f0e57b991002dedfba609a055c98cf461e66c94def7e48"


def fetch_reference(path):
    if not path.exists():
        with urlopen(REFERENCE_URL, timeout=90) as source:
            payload = source.read()
        if hashlib.sha256(payload).hexdigest() != REFERENCE_SHA256:
            raise ValueError("The GSO reference mesh has changed")
        path.write_bytes(payload)
    elif hashlib.sha256(path.read_bytes()).hexdigest() != REFERENCE_SHA256:
        raise ValueError(f"Unexpected reference mesh at {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/meshanything_v2")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fetch_reference(args.output_dir / "reference.obj")
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/models/meshanything_v2/run.sh",
                "--input",
                "/outputs/reference.obj",
                "--output",
                "/outputs/generated.obj",
                "--seed",
                "42",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-meshanythingv2-cpu",
            "python",
            "-m",
            "evaluation.meshanything_v2_gso.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
