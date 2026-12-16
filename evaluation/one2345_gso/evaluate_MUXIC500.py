"""Run the three-object One-2-3-45 evaluation with the shared C500 image."""

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    env = {
        **os.environ,
        "TIANYI_MUXI_OMP_NUM_THREADS": "4",
        "TIANYI_MUXI_PYTHONPATH": (
            "/workspace:/opt/tianyi/one2345:/opt/tianyi/one2345/deps:"
            "/opt/tianyi/zero123:/opt/tianyi/triplanegaussian/deps"
        ),
    }
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.one2345_gso._gso_MUXIC500",
        ],
        env=env,
        check=True,
    )
