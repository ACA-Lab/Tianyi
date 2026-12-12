"""Evaluate LTX-2 depth alignment on the author's city clip on MLU590."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "scripts/run_mlu590.sh"

if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from evaluation.ltx_depth_alignment.evaluate import main

    main(
        model="ltx2_depth_control",
        prepare=(
            RUN,
            "--ltx-depth-guides",
            "-m",
            "evaluation.ltx_depth_alignment._prepare_MLU590",
        ),
        infer=ROOT / "tianyi/platforms/MLU_590/ltx2_depth_control/run.sh",
        score=(RUN, "--ltx-depth-score"),
        output_dir=Path("outputs/ltx2_depth_control-mlu590"),
    )
