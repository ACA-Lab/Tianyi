"""Assess Genfocus K=0 on 50 paired blurred and clean Commons photographs."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="commons_deblur", dataset_profile="a100-cu124-genfocus")
