"""Evaluate OnlyFlow on the ten grayscale VACE cases on MLU590."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from evaluation.onlyflow_vace.evaluate import main

    main(
        model="onlyflow",
        protocol=(
            ROOT / "scripts/run_mlu590.sh",
            "--onlyflow",
            "-m",
            "evaluation.onlyflow_vace._protocol_MLU590",
        ),
        infer=ROOT / "tianyi/platforms/MLU_590/onlyflow/run.sh",
        output_dir=Path("outputs/onlyflow-mlu590"),
    )
