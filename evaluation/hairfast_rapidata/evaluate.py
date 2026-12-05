"""Evaluate HairFastGAN on the 50 frozen Rapidata photo triples."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="hairfast_rapidata", dataset_profile="a100-cu124-hairfastgan-cpu")
