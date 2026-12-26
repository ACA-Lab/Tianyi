"""Evaluate LTX-2 pose control on the author's walking clip on MLU590."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "scripts/run_mlu590.sh"

if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from evaluation.ltx_pose_alignment.evaluate import main

    main(
        model="ltx2_pose_control",
        prepare=(RUN, "--ltx-pose-guides"),
        infer=ROOT / "tianyi/platforms/MLU_590/ltx2_pose_control/run.sh",
        score=(RUN, "--openpose", "-m", "evaluation.ltx_pose_alignment._score_MLU590"),
        output_dir=Path("outputs/ltx2_pose_control-mlu590"),
    )
