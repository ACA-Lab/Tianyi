"""Evaluate a single-image GLB model on the five GSO fixtures with MLU590."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from evaluation.gso_geometry.evaluate import main

    main(
        container=[ROOT / "scripts/run_mlu590.sh", "--3dtopia-metrics", "-m"],
        models=ROOT / "tianyi/platforms/MLU_590",
        suffix="-mlu590",
    )
