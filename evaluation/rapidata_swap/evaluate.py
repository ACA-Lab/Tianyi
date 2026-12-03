"""Evaluate photographic face swaps with two licensed reference images."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="rapidata_swap", dataset_profile="a100-cu124-huggingnft")
