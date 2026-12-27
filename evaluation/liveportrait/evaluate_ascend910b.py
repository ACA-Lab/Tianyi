"""Run and score the LivePortrait author example on Ascend 910B."""

from pathlib import Path

from evaluation.liveportrait.evaluate import run_example

ROOT = Path(__file__).resolve().parents[2]


def main():
    run_example(
        ROOT / "tianyi/platforms/Ascend_910B/liveportrait/run.sh",
        ["bash", ROOT / "scripts/run_ascend910b.sh"],
        ROOT / "outputs/liveportrait-ascend910b",
        __doc__,
        score_env={
            "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/liveportrait:/opt/insightface:/opt/tianyi/wam"
        },
    )


if __name__ == "__main__":
    main()
