"""Evaluate garment extraction on the frozen 50-image VITON-HD subset."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="tryoffanyone", ascend=True, judge_451={"tryoffanyone"})
