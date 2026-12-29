"""Evaluate OnlyFlow on the ten VACE motion-control clips."""

import os
from pathlib import Path

from evaluation.onlyflow_vace.evaluate import ROOT, main

if __name__ == "__main__":
    os.environ["TIANYI_ASCEND_PYTHONPATH"] = "/opt/cpu26:/opt/sd15:/opt/tianyi/onlyflow"
    main(
        model="onlyflow",
        protocol=(
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.onlyflow_vace._protocol_ascend910b",
        ),
        infer=ROOT / "tianyi/platforms/Ascend_910B/onlyflow/run.sh",
        output_dir=Path("outputs/onlyflow_vace_ascend910b"),
    )
