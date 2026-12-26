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
        prepare_command=(
            LAUNCHER,
            "--bernini-r-s2v-inputs",
            "-m",
            "evaluation.bernini_s2v_vbench._prepare",
        ),
        generate_command=(ROOT / "tianyi/platforms/MLU_590/bernini_r_s2v/run.sh",),
        score_command=(
            LAUNCHER,
            "--vbench-t2v",
            "-m",
            "evaluation.vbench_t2v.score_clip",
            "--device",
            "mlu:0",
        ),
        output_name="vbench-mlu590",
    )
