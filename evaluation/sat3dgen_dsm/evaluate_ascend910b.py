"""Evaluate Sat3DGen on the Seattle tile with one Ascend 910B."""

from evaluation.sat3dgen_dsm.evaluate import ROOT, evaluate

if __name__ == "__main__":
    evaluate(
        ROOT / "tianyi/platforms/Ascend_910B/sat3dgen/run.sh",
        [ROOT / "scripts/run_ascend910b.sh", "-m"],
        TIANYI_ASCEND_PYTHONPATH="/opt/tianyi/sat3dgen:/opt/sdxs:/opt/tianyi/wam",
    )
