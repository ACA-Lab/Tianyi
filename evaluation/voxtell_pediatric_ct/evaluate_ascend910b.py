"""Score VoxTell liver and right kidney masks on Ascend 910B."""

import os

from evaluation.voxtell_pediatric_ct.evaluate import ROOT, main

if __name__ == "__main__":
    os.environ["TIANYI_ASCEND_PYTHONPATH"] = (
        "/opt/tianyi/voxtell:/opt/wan:/opt/tianyi/wam"
    )
    main(
        model=ROOT / "tianyi/platforms/Ascend_910B/voxtell/run.sh",
        cpu=(ROOT / "scripts/run_ascend910b.sh", "-m"),
        output=ROOT / "outputs/voxtell/pediatric_ct-ascend910b",
    )
