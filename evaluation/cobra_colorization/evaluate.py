"""Generate and score the 50 Cobra Pepper&Carrot colorization requests."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="cobra_colorization", dataset_profile="a100-cu124-cobra-preprocess")
