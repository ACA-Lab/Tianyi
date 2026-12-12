"""Evaluate the Bernini-R-S2V author demo on MLU590."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts/run_mlu590.sh"


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from evaluation.bernini_s2v_vbench.evaluate import main

    main(
        model="bernini_r_s2v",
        prepare=(LAUNCHER, "--bernini-r-s2v-inputs"),
        infer=ROOT / "tianyi/platforms/MLU_590/bernini_r_s2v/run.sh",
        score=(LAUNCHER, "--vbench-t2v"),
        device="mlu:0",
        output_dir=Path("outputs/bernini_r_s2v/vbench-mlu590"),
    )
