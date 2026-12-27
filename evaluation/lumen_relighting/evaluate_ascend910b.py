"""Run and score the Lumen author example on Ascend 910B."""

from pathlib import Path

from evaluation.lumen_relighting.evaluate import run_example

ROOT = Path(__file__).resolve().parents[2]


def main():
    run_example(
        ROOT / "tianyi/platforms/Ascend_910B/lumen/run.sh",
        ["bash", ROOT / "scripts/run_ascend910b.sh"],
        ROOT / "outputs/lumen/author-ascend910b",
        __doc__,
        score_env={"TIANYI_ASCEND_PYTHONPATH": "/opt/wan"},
    )


if __name__ == "__main__":
    main()
