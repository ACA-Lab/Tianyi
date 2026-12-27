"""Run and score the LivePortrait author example on MetaX C500."""

from pathlib import Path

from evaluation.liveportrait.evaluate import run_example

ROOT = Path(__file__).resolve().parents[2]


def main():
    run_example(
        ROOT / "tianyi/platforms/MUXI_C500/liveportrait/run.sh",
        [ROOT / "scripts/run_muxic500.sh", "--cpu"],
        ROOT / "outputs/liveportrait-muxic500",
        __doc__,
        score_env={
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/liveportrait/deps:/opt/tianyi/insightface:/opt/tianyi/ltx23"
        },
    )


if __name__ == "__main__":
    main()
