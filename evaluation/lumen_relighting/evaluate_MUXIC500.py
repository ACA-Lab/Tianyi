"""Run and score the Lumen author example on MetaX C500."""

from pathlib import Path

from evaluation.lumen_relighting.evaluate import run_example

ROOT = Path(__file__).resolve().parents[2]


def main():
    run_example(
        ROOT / "tianyi/platforms/MUXI_C500/lumen/run.sh",
        [ROOT / "scripts/run_muxic500.sh", "--cpu"],
        ROOT / "outputs/lumen/author-muxic500",
        __doc__,
    )


if __name__ == "__main__":
    main()
