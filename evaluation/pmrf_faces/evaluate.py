"""Generate and score all 50 PMRF blind face restoration examples."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="pmrf_faces", dataset_profile="a100-cu124-pmrf")
