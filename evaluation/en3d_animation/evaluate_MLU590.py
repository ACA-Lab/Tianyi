"""Export and check the En3D SwingDancing example in the MLU590 image."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluate import score

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("en3d_animation",))
    args = parser.parse_args()

    output = ROOT / "outputs" / args.model
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--output",
            "/outputs/swing_dancing.glb",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output)},
        check=True,
    )
    metrics = json.dumps(score(output / "swing_dancing.glb"), indent=2)
    (output / "metrics.json").write_text(metrics + "\n")
    print(metrics)


if __name__ == "__main__":
    main()
